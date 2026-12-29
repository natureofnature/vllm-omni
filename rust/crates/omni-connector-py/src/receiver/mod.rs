// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! MRv2 receive policy. The caller serializes state transitions with its plane
//! lock, but claims and decodes outside that lock. A runtime operation ID is
//! unique across registrations, including reuse of an internal request ID.

mod metadata;
mod payload;

use omni_connector_runtime::Id;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::collections::{HashMap, HashSet};
use std::mem;
use std::sync::{Arc, OnceLock};

pub(crate) use metadata::prompt_ids;
use payload::Schema;

pub(crate) const CREDIT_LIMIT: &str =
    "Rust receive credits exhausted; raise rust_recv_slots for all pending streams";

type Requests = HashSet<String>;
type Metadata = HashMap<String, Py<PyAny>>;
type Failures = HashMap<String, (i64, String)>;
pub(crate) type Signals = (Requests, Requests, Metadata, Requests, Failures);

#[derive(PartialEq, Eq)]
enum Phase {
    Listening,
    Paused,
    StagedFull,
    Finished { skip: bool },
    Failed,
    Withdrawn,
}

#[derive(PartialEq, Eq)]
enum Handoff {
    Hidden,
    Metadata,
    Consumable,
}

struct Registration {
    stream: String,
    client: i64,
    deadline: Option<f64>,
    index: u64,
    phase: Phase,
    credit: Option<Id>,
    hold: bool,
    // In AR mode a handoff strips acknowledged rows, retaining only the
    // persistent fields here. No second copy of the accumulator is staged.
    payload: Option<Py<PyDict>>,
    handoff: Handoff,
}

#[pyclass]
pub(crate) struct Receiver {
    stage: u32,
    streaming: bool,
    schema: Schema,
    registrations: HashMap<String, Registration>,
    operations: HashMap<Id, String>,
    waiting: Requests,
    staged: Requests,
    ready: Requests,
    finished: Requests,
    metadata: Metadata,
    stage_recv: Requests,
    failures: Failures,
    fault: Option<String>,
    // A blocked scheduler sink can delay the pump's registry quarantine.
    // Read this latch immediately before committing model-facing state.
    pub(crate) host_fault: Option<Arc<OnceLock<String>>>,
}

fn check_host(fault: &Option<Arc<OnceLock<String>>>) -> PyResult<()> {
    if let Some(reason) = fault.as_ref().and_then(|f| f.get()) {
        return Err(PyRuntimeError::new_err(reason.clone()));
    }
    Ok(())
}

impl Receiver {
    fn eligible(&self, req: &str) -> Option<&Registration> {
        let r = self.registrations.get(req)?;
        if self.fault.is_some() || r.phase != Phase::Listening || r.credit.is_some() || r.hold {
            return None;
        }
        // The scheduler drain and model handoff can occur in either order.
        if self.streaming
            && !self.schema.ar
            && (r.handoff == Handoff::Consumable
                || self.ready.contains(req)
                || self.metadata.contains_key(req))
        {
            return None;
        }
        Some(r)
    }

    fn clear(&mut self, req: &str) {
        if let Some(op) = self.registrations.get(req).and_then(|r| r.credit) {
            self.operations.remove(&op);
        }
        self.waiting.remove(req);
        self.staged.remove(req);
        self.ready.remove(req);
        self.finished.remove(req);
        self.metadata.remove(req);
        self.stage_recv.remove(req);
        self.failures.remove(req);
    }

    /// A scheduler may retire a skip marker without ever granting a model
    /// slot. Plain EOF without a prompt is meaningful only for chunk streams.
    pub(crate) fn terminal(&self, req: &str) -> Option<(i64, bool)> {
        let r = self.registrations.get(req)?;
        match r.phase {
            Phase::Finished { skip } if skip || self.streaming => Some((r.client, skip)),
            _ => None,
        }
    }

    /// Retain Python values that may be replaced during a guarded transition.
    /// The endpoint drops these references only after unlocking the receiver.
    pub(crate) fn protect(&self, py: Python<'_>, req: &str, held: &mut Vec<Py<PyAny>>) {
        if let Some(p) = self.registrations.get(req).and_then(|r| r.payload.as_ref()) {
            held.push(p.clone_ref(py).into_any());
        }
        if let Some(update) = self.metadata.get(req) {
            held.push(update.clone_ref(py));
        }
    }

    pub(crate) fn protect_all(&self, py: Python<'_>, held: &mut Vec<Py<PyAny>>) {
        for req in self.registrations.keys() {
            self.protect(py, req, held);
        }
    }

    pub(crate) fn protect_staged(&self, py: Python<'_>, held: &mut Vec<Py<PyAny>>) {
        for req in &self.staged {
            self.protect(py, req, held);
        }
    }

    pub(crate) fn protect_claim(&self, py: Python<'_>, op: Id, held: &mut Vec<Py<PyAny>>) {
        if let Some(req) = self.operations.get(&op) {
            self.protect(py, req, held);
        }
    }

    pub(crate) fn discard_all(&mut self) {
        self.registrations.clear();
        self.operations.clear();
        self.staged.clear();
        self.waiting.clear();
        self.drain();
    }

    pub(crate) fn credit_count(&self) -> usize {
        self.operations.len()
    }

    pub(crate) fn failure_count(&self) -> usize {
        self.failures.len()
    }

    pub(crate) fn failed(&self, req: &str) -> bool {
        self.failures.contains_key(req)
    }

    pub(crate) fn fail(&mut self, req: &str, reason: &str) {
        let r = self.registrations.get_mut(req).unwrap();
        match r.phase {
            Phase::Listening | Phase::Paused => {}
            Phase::StagedFull => {
                self.staged.remove(req);
                r.payload = None;
            }
            _ => return,
        }
        if let Some(op) = r.credit.take() {
            self.operations.remove(&op);
        }
        self.waiting.remove(req);
        r.phase = Phase::Failed;
        let message = format!(
            "Stage-{} connector receive failed for request {req:?}: {reason}",
            self.stage
        );
        self.failures.insert(req.to_owned(), (r.client, message));
    }

    fn consume(&mut self, py: Python<'_>, req: &str, data: Py<PyAny>) -> PyResult<()> {
        let incoming = payload::validate(data.into_bound(py))?;
        let r = self.registrations.get_mut(req).unwrap();
        if !self.streaming {
            let inputs = match incoming.get_item("engine_inputs")? {
                Some(value) => payload::validate(value)?,
                None => incoming,
            };
            let payload = inputs.copy()?.unbind();
            check_host(&self.host_fault)?;
            r.payload = Some(payload);
            r.phase = Phase::StagedFull;
            self.staged.insert(req.to_owned());
            return Ok(());
        }

        // Build the update first. Bad metadata or a tensor merge error must
        // leave the prior accumulator intact and the registration reportable.
        let chunk = self.schema.chunk(
            &incoming,
            r.payload.as_ref().map(|p| p.bind(py)),
            self.metadata.get(req),
        )?;
        check_host(&self.host_fault)?;
        r.index += 1;
        if let Some(chunk) = chunk {
            r.handoff = if chunk.consumable {
                Handoff::Consumable
            } else {
                Handoff::Metadata
            };
            r.payload = Some(chunk.payload);
            if let Some(update) = chunk.update {
                self.metadata.insert(req.to_owned(), update);
            }
            if chunk.consumable || chunk.finished || chunk.segment {
                self.ready.insert(req.to_owned());
            }
            if chunk.finished {
                r.phase = Phase::Finished { skip: chunk.skip };
                self.finished.insert(req.to_owned());
            } else if chunk.segment {
                r.phase = Phase::Paused;
            }
        }
        Ok(())
    }
}

#[pymethods]
impl Receiver {
    #[new]
    #[pyo3(signature=(stage,async_chunk,model_mode,resumable,pending_generation,*,route=None))]
    pub(crate) fn new(
        py: Python<'_>,
        stage: u32,
        async_chunk: bool,
        model_mode: &str,
        resumable: bool,
        pending_generation: bool,
        route: Option<Py<crate::policy::StageRoute>>,
    ) -> PyResult<Self> {
        let readiness = route
            .map(|r| r.get().readiness(py, stage, model_mode, async_chunk))
            .transpose()?
            .unwrap_or_default();
        Ok(Self {
            stage,
            streaming: async_chunk,
            schema: Schema::new(
                py,
                model_mode == "ar",
                resumable,
                pending_generation,
                readiness,
            )?,
            registrations: HashMap::new(),
            operations: HashMap::new(),
            waiting: Requests::new(),
            staged: Requests::new(),
            ready: Requests::new(),
            finished: Requests::new(),
            metadata: Metadata::new(),
            stage_recv: Requests::new(),
            failures: Failures::new(),
            fault: None,
            host_fault: None,
        })
    }

    /// Re-parking a live stream is idempotent, even during a destructive
    /// read. A changed wire identity replaces the whole registration.
    #[pyo3(signature=(req,stream,client=0,deadline=None,inline=None))]
    pub(crate) fn register(
        &mut self,
        py: Python<'_>,
        req: &str,
        stream: &str,
        client: i64,
        deadline: Option<f64>,
        inline: Option<Py<PyAny>>,
    ) -> PyResult<Option<String>> {
        if self.stage == 0
            || self
                .registrations
                .get(req)
                .is_some_and(|r| r.stream == stream)
        {
            return Ok(None);
        }
        if !self.streaming {
            super::parse_deadline(deadline)?;
        }
        if self.streaming && inline.is_some() {
            return Err(PyValueError::new_err(
                "inline input requires full payload mode",
            ));
        }
        let inline = inline
            .map(|p| payload::validate(p.into_bound(py))?.copy())
            .transpose()?;
        check_host(&self.host_fault)?;
        let previous = self.retire(req);
        let phase = if inline.is_some() {
            self.staged.insert(req.to_owned());
            Phase::StagedFull
        } else {
            Phase::Listening
        };
        self.registrations.insert(
            req.to_owned(),
            Registration {
                stream: stream.to_owned(),
                client,
                deadline: if self.streaming { None } else { deadline },
                index: 0,
                phase,
                credit: None,
                hold: false,
                payload: inline.map(Bound::unbind),
                handoff: Handoff::Hidden,
            },
        );
        if let Some(reason) = self.fault.clone() {
            self.fail(req, &reason);
        }
        Ok(previous)
    }

    pub(crate) fn stream(&self, req: &str) -> Option<(String, i64)> {
        self.registrations
            .get(req)
            .map(|r| (r.stream.clone(), r.client))
    }

    pub(crate) fn credit(&self, req: &str) -> Option<(String, String, Option<f64>)> {
        let r = self.eligible(req)?;
        Some((
            r.stream.clone(),
            format!("{}_{}_{}", r.stream, self.stage - 1, r.index),
            r.deadline,
        ))
    }

    /// Called under the same lock as credit() and runtime.authorize_recv().
    pub(crate) fn bind(&mut self, req: &str, op: Id, status: &str) -> PyResult<bool> {
        if self.eligible(req).is_none() || self.operations.contains_key(&op) {
            return Err(PyRuntimeError::new_err("invalid receive admission"));
        }
        match status {
            "accepted" => {
                self.waiting.remove(req);
                self.registrations.get_mut(req).unwrap().credit = Some(op);
                self.operations.insert(op, req.to_owned());
            }
            "busy" => {
                self.waiting.insert(req.to_owned());
            }
            // An indefinite stream may never produce a space notification.
            // Waiting here would strand a newly registered request forever.
            "full" => {
                self.fail(req, CREDIT_LIMIT);
                return Err(PyRuntimeError::new_err(CREDIT_LIMIT));
            }
            other => {
                self.fail(req, &format!("Rust receive rejected: {other}"));
                return Ok(true);
            }
        }
        Ok(false)
    }

    pub(crate) fn waiting(&self) -> Vec<String> {
        self.waiting.iter().cloned().collect()
    }

    pub(crate) fn accepts(&self, op: Id, stream: &str, key: &str) -> PyResult<bool> {
        let Some(req) = self.operations.get(&op) else {
            return Ok(false);
        };
        let r = &self.registrations[req];
        if r.stream != stream || key != format!("{}_{}_{}", r.stream, self.stage - 1, r.index) {
            return Err(PyRuntimeError::new_err(
                "receive event does not match its authorized stream and key",
            ));
        }
        Ok(true)
    }

    /// Recheck after unlocked decoding, including the error path. The caller
    /// always acknowledges the runtime event, even when the result is stale.
    #[pyo3(signature=(op,stream,key,payload=None,error=None))]
    pub(crate) fn finish(
        &mut self,
        py: Python<'_>,
        op: Id,
        stream: &str,
        key: &str,
        payload: Option<Py<PyAny>>,
        error: Option<String>,
    ) -> PyResult<Option<String>> {
        if !self.accepts(op, stream, key)? {
            return Ok(None);
        }
        let req = self.operations.remove(&op).unwrap();
        self.registrations.get_mut(&req).unwrap().credit = None;
        match (error, payload) {
            (Some(reason), _) => self.fail(&req, &reason),
            (None, None) => self.fail(&req, "empty stage payload after claim"),
            (None, Some(data)) => {
                if let Err(error) = self.consume(py, &req, data) {
                    self.fail(&req, &format!("apply after claim: {error}"));
                }
            }
        }
        Ok(Some(req))
    }

    pub(crate) fn resume(&mut self, req: &str) {
        if let Some(r) = self.registrations.get_mut(req) {
            if r.phase == Phase::Paused {
                r.phase = Phase::Listening;
                // An early generation resume may race the model handoff.
                // Keep unread audio and let pop() release its credit.
                if self.schema.ar || r.handoff != Handoff::Consumable {
                    r.payload = None;
                    r.handoff = Handoff::Hidden;
                }
            }
        }
    }

    pub(crate) fn hold(&mut self, req: &str, pending: bool) {
        if self.streaming && self.schema.pending_generation {
            if let Some(r) = self.registrations.get_mut(req) {
                r.hold = pending;
            }
        }
    }

    pub(crate) fn withdraw(&mut self, req: &str) {
        self.clear(req);
        if let Some(r) = self.registrations.get_mut(req) {
            r.phase = Phase::Withdrawn;
            r.credit = None;
            r.payload = None;
            r.handoff = Handoff::Hidden;
        }
    }

    pub(crate) fn retire(&mut self, req: &str) -> Option<String> {
        self.clear(req);
        self.registrations.remove(req).map(|r| r.stream)
    }

    pub(crate) fn quarantine(&mut self, reason: &str) {
        if self.fault.is_none() {
            self.fault = Some(reason.to_owned());
            for req in self.registrations.keys().cloned().collect::<Vec<_>>() {
                self.fail(&req, reason);
            }
        }
    }

    pub(crate) fn peek(&self, py: Python<'_>, req: &str) -> Option<Py<PyDict>> {
        let r = self.registrations.get(req)?;
        r.payload
            .as_ref()
            .filter(|_| r.handoff != Handoff::Hidden)
            .map(|p| p.clone_ref(py))
    }

    pub(crate) fn pop(&mut self, py: Python<'_>, req: &str) -> PyResult<Option<Py<PyDict>>> {
        let Some(r) = self
            .registrations
            .get_mut(req)
            .filter(|r| r.handoff != Handoff::Hidden)
        else {
            return Ok(None);
        };
        let retained = if self.streaming && self.schema.ar && r.phase == Phase::Listening {
            Some(payload::retain(r.payload.as_ref().unwrap().bind(py))?)
        } else {
            None
        };
        r.handoff = Handoff::Hidden;
        r.hold = self.streaming && self.schema.pending_generation;
        Ok(mem::replace(&mut r.payload, retained))
    }

    /// This is the full-payload commit point on the model thread. Validate
    /// every update before publishing a single scheduler-ready request.
    pub(crate) fn full_inputs(&mut self, py: Python<'_>) -> PyResult<Option<Py<PyDict>>> {
        if self.staged.is_empty() {
            return Ok(None);
        }
        check_host(&self.host_fault)?;
        let results = PyDict::new(py);
        let mut updates = Metadata::new();
        let mut invalid = Vec::new();
        let mut skipped = Requests::new();
        for req in &self.staged {
            let data = self.registrations[req].payload.as_ref().unwrap().bind(py);
            match self.schema.full_metadata(data) {
                Ok((update, skip)) => {
                    if let Some(update) = update {
                        updates.insert(req.clone(), update);
                    }
                    if skip {
                        skipped.insert(req.clone());
                    }
                }
                Err(error) => {
                    // A malformed claimed input cannot be fetched again. Fail
                    // just its owner and commit the rest of this model step.
                    invalid.push((req.clone(), format!("full input metadata: {error}")));
                    continue;
                }
            }
            // Isolate the model's top-level keys from caller mutations.
            results.set_item(req, data.copy()?)?;
        }
        check_host(&self.host_fault)?;
        for (req, reason) in invalid {
            self.fail(&req, &reason);
        }
        self.metadata.extend(updates);
        for req in self.staged.drain() {
            let r = self.registrations.get_mut(&req).unwrap();
            r.phase = Phase::Finished {
                skip: skipped.contains(&req),
            };
            r.handoff = Handoff::Consumable;
            self.stage_recv.insert(req);
        }
        Ok((!results.is_empty()).then(|| results.unbind()))
    }

    pub(crate) fn has_output(&self) -> bool {
        !self.ready.is_empty()
            || !self.finished.is_empty()
            || !self.metadata.is_empty()
            || !self.stage_recv.is_empty()
            || !self.failures.is_empty()
    }

    pub(crate) fn drain(&mut self) -> Signals {
        (
            mem::take(&mut self.ready),
            mem::take(&mut self.finished),
            mem::take(&mut self.metadata),
            mem::take(&mut self.stage_recv),
            mem::take(&mut self.failures),
        )
    }
}
