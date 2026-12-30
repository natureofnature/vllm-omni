// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Synchronous diffusion payload policy. The KV owner and this handle share
//! a stage lifetime, but a successful receipt on one path never replaces the
//! verdict on the other path.
use super::*;
use crate::codec;
use collective::Group;
use pyo3::types::PyString;
use sha2::{Digest, Sha256};

mod groups;
mod ownership;
mod public;
mod receipt;
mod receive;
mod route;
pub(super) use route::configured_sender;
mod send;
mod worker;

pub(super) use ownership::Ownership;
use ownership::Reservation;

const HANDLE: &str = "_stage_payload_transfer";
const MARKER: &str = "_stage_receipt_transfer";

fn interrupt(py: Python<'_>, reason: &PyErr) -> bool {
    !reason.is_instance_of::<pyo3::exceptions::PyException>(py)
        || reason.is_instance_of::<pyo3::exceptions::PyMemoryError>(py)
        || reason
            .get_type(py)
            .name()
            .is_ok_and(|n| n.to_string_lossy().ends_with("OutOfMemoryError"))
}

fn permanent(py: Python<'_>, reason: PyErr) -> PyErr {
    if interrupt(py, &reason) {
        return reason;
    }
    match py
        .import("vllm_omni.distributed.omni_connectors.connectors.base")
        .and_then(|m| m.getattr("PermanentTransferError"))
        .and_then(|t| t.call1((reason.to_string(),)))
    {
        Ok(value) => {
            let out = PyErr::from_value(value);
            out.set_cause(py, Some(reason));
            out
        }
        Err(e) => e,
    }
}

fn names(value: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    if value.is_instance_of::<PyString>() {
        return Err(invalid("expected a sequence of stage fields"));
    }
    let fields = value.extract::<Vec<String>>()?;
    let mut seen = HashSet::new();
    for field in &fields {
        if field.is_empty()
            || matches!(field.as_str(), HANDLE | MARKER | "additional_information")
            || !seen.insert(field)
        {
            return Err(invalid("empty, duplicate or reserved stage field"));
        }
    }
    Ok(fields)
}

fn fields(config: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<String>> {
    attr(config, name)?
        .map(|v| names(&v))
        .transpose()
        .map(Option::unwrap_or_default)
}

// A direct paired listener has one fixed direction. The model can
// declare an incoming engine edge independent of its outgoing KV edge.
// Check the payload requirements both before opening the SDK and again
// against the stage's actual settings at bind time.
fn check_pair(
    cfg: &Settings,
    stage: u32,
    source: Option<u32>,
    input: bool,
    output: bool,
) -> PyResult<()> {
    if (cfg.registered_read() || cfg.tp_pair) && (input || output) {
        return Err(invalid("device READ cache cannot carry diffusion payloads"));
    }
    if !cfg.paired() || (!input && !output) {
        return Ok(());
    }
    if cfg.stage != Some(stage)
        || cfg.source.is_none()
        || cfg.target.is_none()
        || cfg.source == cfg.target
        || (input && (cfg.target != Some(stage) || source != cfg.source))
        || (output && cfg.source != Some(stage))
    {
        return Err(invalid(
            "paired diffusion payload direction does not match its configured edge",
        ));
    }
    Ok(())
}

pub(super) fn preflight_pair(
    cfg: &Settings,
    raw: &Bound<'_, PyDict>,
    outer: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    let fields_present = |name: &str| -> PyResult<bool> {
        if let Some(outer) = outer {
            let present = !fields(outer, name)?.is_empty();
            if present || !(cfg.registered_read() || cfg.tp_pair) {
                return Ok(present);
            }
        }
        raw.get_item(name)?
            .filter(|v| !v.is_none())
            .map(|v| names(&v).map(|keys| !keys.is_empty()))
            .transpose()
            .map(|v| v.unwrap_or(false))
    };
    let input = fields_present("stage_input_payload_keys")?;
    let output = fields_present("stage_output_payload_keys")?;
    if (cfg.registered_read() || cfg.tp_pair)
        && (input || output || fields_present("stage_input_optional_payload_keys")?)
    {
        return Err(invalid("device READ cache cannot carry diffusion payloads"));
    }
    let local = outer
        .map(|o| attr(o, "stage_id"))
        .transpose()?
        .flatten()
        .map(|id| settings::integer(&id))
        .transpose()?;
    if local.zip(cfg.stage).is_some_and(|(a, b)| a != b) {
        return Err(invalid(
            "paired diffusion stage and native endpoint disagree",
        ));
    }
    if !input && !output {
        return Ok(());
    }
    let local = local.or(cfg.stage).unwrap_or_default();
    let source = input_source(cfg, raw, local, input)?;
    check_pair(cfg, local, source, input, output)
}

fn input_source(
    cfg: &Settings,
    raw: &Bound<'_, PyDict>,
    local: u32,
    input: bool,
) -> PyResult<Option<u32>> {
    if let Some(sources) = raw
        .get_item("engine_input_source")?
        .filter(|v| !v.is_none())
    {
        if cfg.paired() && input && sources.len()? > 1 {
            return Err(invalid("paired diffusion input requires a single source"));
        }
        if !sources.is_empty()? {
            return settings::integer(&sources.get_item(0)?).map(Some);
        }
    }
    Ok(cfg.source.filter(|s| *s != local))
}

fn request_id(req: &Bound<'_, PyAny>) -> PyResult<String> {
    request::id(req)?
        .filter(|s| !s.is_empty())
        .ok_or_else(|| invalid("missing diffusion request ID"))
}

fn wire_id(req: &Bound<'_, PyAny>, id: &str) -> PyResult<String> {
    let name = attr(req, "external_req_id")?
        .map(|v| v.extract::<String>())
        .transpose()?;
    Ok(name
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| id.to_owned()))
}

fn key(req: &Bound<'_, PyAny>, id: &str, from: u32) -> PyResult<String> {
    let name = wire_id(req, id)?;
    route::opaque(format!("{name}_{from}_0"))
}

#[derive(Default)]
struct Tally {
    committed: u64,
    rejected: u64,
    uncertain: u64,
    claimed: u64,
    applied: u64,
    inline: u64,
    errors: u64,
}

struct Change<'py> {
    owner: Bound<'py, PyDict>,
    values: Bound<'py, PyDict>,
}

#[pyclass(frozen, module = "_omni_shm")]
pub(in crate::kv) struct StageTransfer {
    owner: Arc<Session>,
    stage: u32,
    source: Option<u32>,
    target: Option<u32>,
    inputs: Vec<String>,
    optional: HashSet<String>,
    outputs: Vec<String>,
    scope: Option<String>,
    atomic: bool,
    worker: std::sync::OnceLock<worker::Origin>,
    peer: Option<Address>,
    supported: bool,
    tally: Mutex<Tally>,
}

impl StageTransfer {
    /// Apply prebuilt changes to raw request/output attributes without
    /// user setters. A fault after the vote must fence the whole session.
    fn install<'py>(&self, changes: impl IntoIterator<Item = Change<'py>>) -> PyResult<()> {
        for change in changes {
            if let Err(e) = change.owner.update(change.values.as_mapping()) {
                self.owner.state.lock().unwrap().closed = true;
                self.owner.changed.notify_all();
                return Err(e);
            }
        }
        Ok(())
    }

    pub(super) fn open(
        owner: Arc<Session>,
        config: &Bound<'_, PyAny>,
        groups: &Bound<'_, PyDict>,
    ) -> PyResult<Self> {
        owner.check()?;
        let inputs = fields(config, "stage_input_payload_keys")?;
        let outputs = fields(config, "stage_output_payload_keys")?;
        let optional = fields(config, "stage_input_optional_payload_keys")?
            .into_iter()
            .collect::<HashSet<_>>();
        if optional.iter().any(|n| !inputs.contains(n)) {
            return Err(invalid("optional stage fields must be declared inputs"));
        }
        let local = attr(config, "stage_id")?
            .map(|v| settings::integer(&v))
            .transpose()?;
        if local.zip(owner.cfg.stage).is_some_and(|(a, b)| a != b) {
            return Err(invalid("diffusion stage and native endpoint disagree"));
        }
        let stage = local.or(owner.cfg.stage).unwrap_or_default();
        let mut source = owner.cfg.source.filter(|id| *id != stage);
        let mut scope = None;
        let mut atomic = false;
        if let Some(raw) = attr(config, "omni_kv_config")? {
            if let Some(spec) = raw
                .cast::<PyDict>()?
                .get_item("connector_config")?
                .filter(|v| !v.is_none())
            {
                atomic = spec
                    .cast::<PyDict>()?
                    .get_item("atomic_chunk_shm")?
                    .filter(|v| !v.is_none())
                    .map(|value| value.extract::<bool>())
                    .transpose()?
                    .unwrap_or(false);
                scope = spec
                    .cast::<PyDict>()?
                    .get_item("wakeup_scope")?
                    .filter(|v| !v.is_none())
                    .map(|value| value.extract::<String>())
                    .transpose()?;
            }
            source = input_source(&owner.cfg, raw.cast::<PyDict>()?, stage, !inputs.is_empty())?;
        }
        let target = owner.cfg.target.filter(|id| *id != stage);
        check_pair(
            &owner.cfg,
            stage,
            source,
            !inputs.is_empty(),
            !outputs.is_empty(),
        )?;
        if !inputs.is_empty() || !outputs.is_empty() {
            if owner.binding.is_some() {
                return Err(invalid("KV request cannot carry separate stage payloads"));
            }
            if owner.cfg.connector.is_none() {
                return Err(invalid("native diffusion stage requires a connector"));
            }
            if local.is_none() && owner.cfg.stage.is_none() {
                return Err(invalid("missing diffusion stage ID"));
            }
        }
        if !outputs.is_empty() && (target.is_none() || owner.cfg.source != Some(stage)) {
            return Err(invalid("missing outgoing diffusion edge"));
        }
        // A KV-only CFG stage does not participate in payload fanout.
        // An unexpected explicit handle still fails at its boundary.
        let layout = groups::layout(&owner, config, groups);
        let supported =
            layout.is_ok() && owner.cfg.connector.is_some() && !owner.cfg.registered_read();
        if !inputs.is_empty() || !outputs.is_empty() {
            layout?;
        }
        let peer = if inputs.is_empty() && outputs.is_empty() {
            None
        } else if owner.cfg.paired() {
            // A publication receipt cannot authorize a callback or
            // control address. Check the actual startup projection.
            owner
                .endpoint()?
                .paired_sender()
                .map(|(host, port)| Address { host, port })
        } else {
            route::configured_peer(config)?
        };
        Ok(Self {
            owner,
            stage,
            source,
            target,
            inputs,
            optional,
            outputs,
            scope,
            atomic,
            worker: std::sync::OnceLock::new(),
            peer,
            supported,
            tally: Mutex::default(),
        })
    }
}

fn digest(data: &Bound<'_, PyAny>) -> PyResult<String> {
    let encoded = codec::encode(data.py(), data)?;
    Ok(format!("{:x}", Sha256::digest(encoded)))
}

#[pymethods]
impl StageTransfer {
    /// Called only by the internal stage message constructors. This tag
    /// detects a changed descriptor across the worker handoff. Admission
    /// depends on the trusted request field, never on prompt contents.
    #[staticmethod]
    pub(super) fn _bind(request_id: &str, handle: &Bound<'_, PyAny>) -> PyResult<String> {
        Ok(format!("{}:{}", request_id, digest(handle)?))
    }

    /// Only the orchestrator knows the admission's opaque stream.
    #[staticmethod]
    #[pyo3(signature=(prompt, request_id, stream, edge, origin, frame=None))]
    fn _worker_input<'py>(
        prompt: &Bound<'py, PyDict>,
        request_id: &str,
        stream: &str,
        edge: (u32, u32, u32, usize),
        origin: &Bound<'py, PyBytes>,
        frame: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyBytes>)> {
        worker::issue(prompt, request_id, stream, edge, origin, frame)
    }

    #[staticmethod]
    fn _prepare_worker_frame(frame: &Bound<'_, PyBytes>) -> PyResult<public::PreparedFrame> {
        public::prepare(frame)
    }

    #[staticmethod]
    #[pyo3(signature=(prompt,request,stage,inputs,optional,frame=None,original=None))]
    fn _external_input<'py>(
        prompt: &Bound<'py, PyDict>,
        request: &str,
        stage: u32,
        inputs: Vec<String>,
        optional: Vec<String>,
        frame: Option<&Bound<'py, public::PreparedFrame>>,
        original: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<(Bound<'py, PyDict>, Option<Bound<'py, PyBytes>>)> {
        public::external(prompt, request, stage, inputs, optional, frame, original)
    }

    fn authorize_worker<'py>(
        &self,
        edge: &Bound<'py, PyAny>,
        provider: &Bound<'py, PyAny>,
        report: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let _turn = self.owner.collective(report.py());
        worker::authorize(self, edge, provider, report)
    }

    #[getter]
    fn leader(&self) -> bool {
        self.owner.groups.world.rank == 0
    }

    fn deployment<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.owner.check()?;
        let report = PyDict::new(py);
        let world = &self.owner.groups.world;
        report.set_item("rank", world.rank)?;
        report.set_item("world_size", world.size)?;
        let ranks = if world.size == 1 {
            vec![0usize]
        } else {
            world
                .handle(py)?
                .getattr("ranks")?
                .extract::<Vec<usize>>()?
        };
        report.set_item("ranks", ranks)?;
        report.set_item("endpoint", self.owner.endpoint.is_some())?;
        report.set_item("stage", self.stage)?;
        report.set_item("provider", self.owner.cfg.connector.as_deref())?;
        report.set_item("scope", self.scope.as_deref())?;
        report.set_item("source", self.source)?;
        report.set_item("target", self.target)?;
        let identity = |edge: Option<(u32, u32)>| -> PyResult<Option<String>> {
            match (edge, self.scope.as_deref()) {
                (Some(edge), Some(scope)) if self.leader() && self.supported => self
                    .owner
                    .endpoint()?
                    .payload_identity(py, edge, self.stage, scope),
                _ => Ok(None),
            }
        };
        report.set_item(
            "inbound_identity",
            identity(self.source.map(|s| (s, self.stage)))?,
        )?;
        report.set_item(
            "outbound_identity",
            identity(self.target.map(|t| (self.stage, t)))?,
        )?;
        report.set_item("inputs", &self.inputs)?;
        report.set_item("outputs", &self.outputs)?;
        let mut optional: Vec<_> = self.optional.iter().collect();
        optional.sort();
        report.set_item("optional", optional)?;
        report.set_item("active", self.supported)?;
        report.set_item("authorized", self.worker.get().is_some())?;
        Ok(report)
    }

    #[pyo3(signature=(request,device=None,*,retry_seconds=2.0))]
    fn receive(
        &self,
        request: &Bound<'_, PyAny>,
        device: Option<&Bound<'_, PyAny>>,
        retry_seconds: f64,
    ) -> PyResult<()> {
        // A cache-only receipt is verified at the KV collective. No
        // participant may return early with a local descriptor error.
        if self.owner.binding.is_some() {
            return Ok(());
        }
        if request::id(request)
            .ok()
            .flatten()
            .is_some_and(|id| request::dummy(&id))
        {
            return Ok(());
        }
        if !self.supported {
            let explicit = attr(request, "prompt")?
                .and_then(|p| p.cast_into::<PyDict>().ok())
                .is_some_and(|d| {
                    d.contains(HANDLE).unwrap_or(false) || d.contains(MARKER).unwrap_or(false)
                });
            if explicit
                || attr(request, "stage_payload_receipt")?.is_some()
                || attr(request, "_stage_payload_tag")?.is_some()
            {
                return Err(permanent(
                    request.py(),
                    invalid("explicit diffusion handle without a supported route"),
                ));
            }
            return Ok(());
        }
        let _turn = self.owner.collective(request.py());
        self.receive_one(request, device, retry_seconds)
            .map_err(|e| {
                self.tally.lock().unwrap().errors += 1;
                permanent(request.py(), e)
            })
    }

    fn send(
        &self,
        py: Python<'_>,
        requests: &Bound<'_, PyList>,
        outputs: &Bound<'_, PyList>,
    ) -> PyResult<()> {
        if self.outputs.is_empty()
            || (!requests.is_empty()
                && requests.len() == outputs.len()
                && requests.iter().all(|r| {
                    request::id(&r)
                        .ok()
                        .flatten()
                        .is_some_and(|id| request::dummy(&id))
                }))
        {
            return Ok(());
        }
        let _turn = self.owner.collective(py);
        self.publish(py, requests, outputs).map_err(|e| {
            self.tally.lock().unwrap().errors += 1;
            permanent(py, e)
        })
    }

    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let counts = {
            let t = self.tally.lock().unwrap();
            [
                ("committed", t.committed),
                ("rejected", t.rejected),
                ("uncertain", t.uncertain),
                ("claimed", t.claimed),
                ("applied", t.applied),
                ("inline", t.inline),
                ("errors", t.errors),
            ]
        };
        let (active, failed, fenced) = {
            let state = self.owner.state.lock().unwrap();
            (
                state.stage.active.len(),
                state.stage.failed.len(),
                state.stage.uncertain.len(),
            )
        };
        let out = PyDict::new(py);
        out.set_item("active", active)?;
        out.set_item("failed", failed)?;
        out.set_item("fenced", fenced)?;
        for (name, value) in counts {
            out.set_item(name, value)?;
        }
        out.set_item(
            "rejection_reason",
            (counts[1].1 != 0).then_some("provider rejected publication"),
        )?;
        Ok(out)
    }
}

fn validate_handle(
    raw: &Bound<'_, PyDict>,
    key: &str,
    from: u32,
    to: u32,
) -> PyResult<Vec<String>> {
    if required(raw, "key")?.extract::<String>()? != key
        || settings::integer(&required(raw, "from_stage")?)? != from
        || settings::integer(&required(raw, "to_stage")?)? != to
    {
        return Err(invalid(
            "diffusion handle does not match request and stage route",
        ));
    }
    let size = required(raw, "size_bytes")?;
    if size.is_instance_of::<pyo3::types::PyBool>()
        || !(1..=codec::MAX_FRAME_BYTES).contains(&size.extract::<usize>()?)
    {
        return Err(invalid("invalid diffusion handle size"));
    }
    let fields = names(&required(raw, "payload_keys")?)?;
    if fields.is_empty() {
        return Err(invalid("empty diffusion handle field list"));
    }
    if let Some(value) = raw.get_item("metadata")?.filter(|v| !v.is_none()) {
        value.cast::<PyDict>()?;
    }
    Ok(fields)
}
