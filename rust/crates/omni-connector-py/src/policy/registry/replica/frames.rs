// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! The scheduler authorizes each ordered MP broadcast, including zero-token
//! commands. Rank-local readers have no authority to stamp new admissions.

use super::*;
use pyo3::types::{PyDict, PySet};
use sha2::{Digest, Sha256};
use std::sync::atomic::Ordering;

fn invalid() -> PyErr {
    PyValueError::new_err("invalid or stale native language command")
}

fn advance(current: &AtomicU64, ordinal: u64) -> PyResult<()> {
    current
        .compare_exchange(
            ordinal,
            ordinal.checked_add(1).ok_or_else(invalid)?,
            Ordering::AcqRel,
            Ordering::Acquire,
        )
        .map_err(|_| invalid())?;
    Ok(())
}

pub(super) fn issue<'py>(
    owner: &ReplicaOwner,
    frame: &Bound<'py, PyAny>,
) -> PyResult<(u64, Bound<'py, PyBytes>)> {
    if !owner.resource_ids || owner.widths != [1, 4, 1] {
        return Err(invalid());
    }
    let ordinal = owner.ordinal.load(Ordering::Acquire);
    let digest = manifest(&owner.enrollment, &owner.incarnation, ordinal, frame)?;
    advance(&owner.ordinal, ordinal)?;
    Ok((ordinal, PyBytes::new(frame.py(), &digest)))
}

#[pyclass(frozen, module = "_omni_shm")]
pub(crate) struct Reader {
    enrollment: String,
    incarnation: String,
    ordinal: AtomicU64,
}

impl Reader {
    pub(super) fn new(enrollment: String, incarnation: String) -> PyResult<Self> {
        if !uuid4(&enrollment) || !uuid4(&incarnation) || enrollment == incarnation {
            return Err(invalid());
        }
        Ok(Self {
            enrollment,
            incarnation,
            ordinal: AtomicU64::new(0),
        })
    }
}

#[pymethods]
impl Reader {
    fn watch(
        &self,
        worker: &Bound<'_, PyAny>,
        rank: u32,
        parent: u32,
        child: u32,
        budget: u32,
    ) -> PyResult<super::watch::Watch> {
        super::watch::Watch::new(worker, &self.enrollment, rank, parent, child, budget)
    }

    fn resource(&self, py: Python<'_>, worker_id: &str) -> PyResult<Option<Py<PyAny>>> {
        resource(py, worker_id)
    }
    fn read<'py>(
        &self,
        frame: &Bound<'py, PyAny>,
        ticket: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        if !ticket.is_exact_instance_of::<PyTuple>()
            || ticket.len()? != 2
            || !ticket.get_item(0)?.is_exact_instance_of::<PyInt>()
        {
            return Err(invalid());
        }
        let (ordinal, claimed) = ticket.extract::<(u64, Bound<PyBytes>)>()?;
        if ordinal != self.ordinal.load(Ordering::Acquire)
            || claimed.as_bytes() != manifest(&self.enrollment, &self.incarnation, ordinal, frame)?
        {
            return Err(invalid());
        }
        Ok(claimed)
    }
    fn commit(&self, ordinal: u64) -> PyResult<()> {
        advance(&self.ordinal, ordinal)
    }
}

type Cut = (i64, i64, i64, Vec<i64>, Vec<i64>);
type Carry = (String, String, String, Option<Cut>, String);

// Only ordered ownership/control fields enter the digest. Model tensors,
// audio, images and sampled token payloads are left in their original buffers.
fn manifest(
    enrollment: &str,
    incarnation: &str,
    ordinal: u64,
    frame: &Bound<'_, PyAny>,
) -> PyResult<[u8; 32]> {
    let py = frame.py();
    let mut digest = Sha256::new();
    macro_rules! field {
        ($value:expr) => {{
            digest.update(serde_json::to_vec(&$value).map_err(|_| invalid())?);
            digest.update(b"\n");
        }};
    }
    field!((enrollment, incarnation, ordinal));
    let new = frame.getattr("scheduled_new_reqs")?;
    field!(new.len()?);
    for row in new.cast::<PyList>()?.iter() {
        let key: String = row.getattr("req_id")?.extract()?;
        let wire: String = row.getattr("external_req_id")?.extract()?;
        if key.split_once('.').map(|p| p.0) != Some(wire.as_str()) {
            return Err(invalid());
        }
        let buffer = row.getattr("model_intermediate_buffer")?;
        let meta = buffer
            .cast::<PyDict>()
            .ok()
            .map(|d| d.get_item("duplex"))
            .transpose()?
            .flatten()
            .filter(|d| !d.is_none());
        match (resource(py, &key)?, meta) {
            (None, None) => {}
            (Some(fields), Some(meta)) => {
                let fields = fields.bind(py);
                let epoch = meta.get_item("epoch")?;
                if !epoch.is_exact_instance_of::<PyInt>()
                    || !epoch.eq(fields.getattr("epoch")?)?
                    || !meta
                        .get_item("session_id")?
                        .eq(fields.getattr("session_id")?)?
                {
                    return Err(invalid());
                }
            }
            _ => return Err(invalid()),
        };
        field!(key);
        super::control::new_row(&mut digest, &row)?;
    }
    let cached = frame
        .getattr("scheduled_cached_reqs")?
        .getattr("req_ids")?
        .extract::<Vec<String>>()?;
    for key in &cached {
        resource(py, key)?;
    }
    field!(cached);
    super::control::positions(&mut digest, frame)?;
    let counts = frame.getattr("num_scheduled_tokens")?;
    field!(counts.len()?);
    for (key, value) in counts.cast::<PyDict>()?.iter() {
        let key = key.extract::<String>()?;
        resource(py, &key)?;
        field!((key, value.extract::<u64>()?));
    }
    field!(frame
        .getattr("total_num_scheduled_tokens")?
        .extract::<u64>()?);
    for name in [
        "finished_req_ids",
        "preempted_req_ids",
        "discarded_req_ids",
        "data_plane_terminal_req_ids",
        "input_terminal_req_ids",
        "input_segment_finished_req_ids",
        "resume_chunk_receivers",
    ] {
        let value = frame.getattr(name)?;
        let mut ids = Vec::new();
        if !value.is_none() {
            for key in value.cast::<PySet>()?.iter() {
                let key = key.extract::<String>()?;
                resource(py, &key)?;
                ids.push(key);
            }
            ids.sort_unstable();
        }
        field!(ids);
    }
    let commits = frame.getattr("chunk_commits")?;
    field!(commits.len()?);
    for op in commits.cast::<PyList>()?.iter() {
        let key = op.getattr("request_id")?.extract::<String>()?;
        resource(py, &key)?;
        field!((
            key,
            op.getattr("segment_finished")?.extract::<bool>()?,
            op.getattr("request_finished")?.extract::<bool>()?,
            op.getattr("discard")?.extract::<bool>()?,
            op.getattr("token_ids")?.extract::<Vec<i64>>()?
        ));
    }
    let ops = frame.getattr("duplex_carry_ops")?.extract::<Vec<Carry>>()?;
    for (kind, session, key, cut, source) in &ops {
        if session.is_empty()
            || !matches!(kind.as_str(), "keep" | "hand" | "restore" | "drop")
            || (kind == "drop") != key.is_empty()
            || (kind == "restore") == source.is_empty()
            || (kind != "keep" && cut.is_some())
        {
            return Err(invalid());
        }
        for id in [key, source].into_iter().filter(|id| !id.is_empty()) {
            if !resource(py, id)?
                .ok_or_else(invalid)?
                .bind(py)
                .getattr("session_id")?
                .eq(session.as_str())?
            {
                return Err(invalid());
            }
        }
    }
    field!(ops);
    for name in [
        "pending_input_registrations",
        "pending_request_prewarms",
        "omni_checkpoint_ops",
        "finished_requests_needing_kv_transfer",
    ] {
        if frame.getattr(name)?.is_truthy()? {
            return Err(invalid());
        }
    }
    Ok(digest.finalize().into())
}
