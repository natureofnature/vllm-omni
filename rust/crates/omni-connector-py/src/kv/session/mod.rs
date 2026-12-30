// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Stage-local KV lifecycle. Diffusion borrows this endpoint for its payload
//! edges. The AR model runner owns a separate KV endpoint from its MRv2
//! output plane. Never enter Python, device code or an endpoint with the
//! session mutex held. The only blocking lock waits detach from CPython.
use super::*;
use crate::policy::RequestEdge;
use crate::provider::{CachePublication, NativeEndpoint, ReadLease};
use omni_connector_shm::transfer::monotonic;
use pyo3::exceptions::PyRuntimeError;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

mod admission;
mod collective;
mod fetch;
mod lease;
mod outbox;
mod prefetch;
mod request;
mod send;
mod settings;
mod stage;
mod store;

pub(super) use stage::StageTransfer;

use collective::Groups;
use lease::Flight;
use request::{Batch, Plan};
use settings::{Address, Settings};

type Receipt = (Option<Py<PyDict>>, usize);
type Stages = (Option<String>, Option<String>);

fn invalid(reason: impl Into<String>) -> PyErr {
    PyValueError::new_err(reason.into())
}
fn failed(reason: impl Into<String>) -> PyErr {
    PyRuntimeError::new_err(reason.into())
}

fn terminal(py: Python<'_>, request: &str, cause: impl std::fmt::Display) -> PyErr {
    let message = format!("Permanent KV transfer failure for {request}: {cause}");
    match py
        .import("vllm_omni.distributed.omni_connectors.kv_transfer_manager")
        .and_then(|m| m.getattr("KVPrefetchConsumeError"))
        .and_then(|ty| ty.call1((message,)))
    {
        Ok(e) => PyErr::from_value(e),
        Err(e) => e,
    }
}

fn duration(timeout: f64) -> PyResult<Duration> {
    Duration::try_from_secs_f64(timeout)
        .map_err(|_| invalid("expected a finite nonnegative KV timeout"))
}

fn deadline(timeout: Duration) -> PyResult<Duration> {
    if timeout.is_zero() {
        return Ok(Duration::ZERO);
    }
    monotonic()?
        .checked_add(timeout)
        .ok_or_else(|| invalid("KV deadline overflow"))
}

fn namespace(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    py.import("types")?.getattr("SimpleNamespace")?.call0()
}

fn attr<'py>(object: &Bound<'py, PyAny>, name: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
    match object.getattr(name) {
        Ok(v) => Ok((!v.is_none()).then_some(v)),
        Err(e) if e.is_instance_of::<pyo3::exceptions::PyAttributeError>(object.py()) => Ok(None),
        Err(e) => Err(e),
    }
}

#[derive(Default)]
struct State {
    stage: stage::Ownership,
    store: store::Ledger,
    outbox: HashMap<String, outbox::Lease>,
    receive_owners: HashMap<String, String>,
    collective: bool,
    closed: bool,
    stopped: bool,
    aliases: HashMap<String, Arc<ReadLease>>,
    foreground: HashMap<String, Arc<ReadLease>>,
    poisoned: HashSet<String>,
    unsettled: HashMap<String, Arc<ReadLease>>,
    // Until explicit abort, reject wire-ID replays even if no put was
    // attempted. An uncertain publication stays fenced until shutdown.
    failed_sends: HashMap<String, Option<String>>,
    sending: bool,
    address: Option<Address>,
    prefetch: Option<prefetch::Pending>,
    sent: u64,
    claimed: u64,
    decoded: u64,
    prefetched: u64,
    misses: u64,
    errors: u64,
}

struct Session {
    cfg: Settings,
    binding: Option<admission::Binding>,
    groups: Groups,
    endpoint: Option<Py<NativeEndpoint>>,
    state: Mutex<State>,
    changed: Condvar,
}

impl Session {
    fn store_link(&self) -> Option<&store::Link> {
        self.binding.as_ref()?.store()
    }
    fn detached_api(&self) -> PyResult<()> {
        if self.binding.is_some() {
            return Err(invalid(
                "activated KV transfer requires an admitted request",
            ));
        }
        Ok(())
    }
    fn endpoint(&self) -> PyResult<&NativeEndpoint> {
        self.endpoint
            .as_ref()
            .map(Py::get)
            .ok_or_else(|| failed("native KV connector is disabled"))
    }
    fn check(&self) -> PyResult<()> {
        if self.state.lock().unwrap().closed {
            Err(failed("native KV session is closed"))
        } else {
            Ok(())
        }
    }
    fn check_read_address(&self, address: Option<&Address>) -> PyResult<()> {
        if self.cfg.registered_read() || self.cfg.tp_pair {
            if let Some(address) = address {
                let (host, port) = self
                    .endpoint()?
                    .paired_sender()
                    .ok_or_else(|| invalid("missing fixed device READ sender"))?;
                let expected =
                    omni_connector_runtime::kv::rank_port(address.port, self.cfg.topo.sizes().2)
                        .map_err(invalid)?;
                if address.host != host || expected != port {
                    return Err(invalid(
                        "device READ sender differs from the configured contact",
                    ));
                }
            }
        }
        Ok(())
    }
    fn address(&self, per_call: Option<&Bound<'_, PyDict>>) -> PyResult<Option<Address>> {
        let address = match Address::resolve(per_call, self.cfg.source)? {
            Some(v) => Some(v),
            None => self
                .state
                .lock()
                .unwrap()
                .address
                .clone()
                .or_else(|| self.cfg.configured_sender.clone()),
        };
        if self.cfg.registered_read() || self.cfg.tp_pair {
            // A request may corroborate the configured peer. Only the
            // authenticated discovery protocol supplies its descriptor.
            self.check_read_address(address.as_ref())?;
            return Ok(None);
        }
        Ok(address)
    }
}

#[pyclass(frozen, module = "_omni_shm")]
pub(super) struct KVTransfer(Arc<Session>);

#[pymethods]
impl KVTransfer {
    /// Payload-only followers use the leader's broadcast. In particular
    /// they must not try to bind the leader's publication port.
    #[staticmethod]
    fn needs_endpoint(config: &Bound<'_, PyDict>, groups: &Bound<'_, PyDict>) -> PyResult<bool> {
        Ok(settings::flag(config, "need_send_cache")?
            || settings::flag(config, "need_recv_cache")?
            || collective::Group::read(groups, "world")?.rank == 0)
    }

    #[new]
    #[pyo3(signature=(config, connector, groups, collector=None,*,request_edge=None))]
    fn new(
        config: &Bound<'_, PyDict>,
        connector: Option<Py<NativeEndpoint>>,
        groups: &Bound<'_, PyDict>,
        collector: Option<&Bound<'_, PyAny>>,
        request_edge: Option<PyRef<'_, RequestEdge>>,
    ) -> PyResult<Self> {
        let pp = groups.get_item("pp")?.filter(|v| !v.is_none());
        let input_groups = groups;
        let groups = Groups::read(groups)?;
        let cfg = Settings::parse(
            config,
            settings::bagel(collector)?,
            groups.tp.rank,
            groups.tp.size,
        )?;
        // Also check manually supplied endpoints. An inactive cache session
        // can otherwise bypass projection and attach a diffusion payload.
        if !cfg.registered_read()
            && connector.as_ref().is_some_and(|endpoint| {
                crate::provider::is_device_read(endpoint.get().provider_name())
            })
        {
            return Err(invalid("device READ endpoint and KV profile disagree"));
        }
        if cfg.connector.is_some() != connector.is_some()
            && (connector.is_some() || cfg.send || cfg.recv || groups.world.rank == 0)
        {
            return Err(invalid("KV connector and endpoint configuration disagree"));
        }
        cfg.validate_groups(&groups)?;
        if cfg.tp_pair && !request_edge.as_ref().is_some_and(|edge| edge.hunyuan_tp2()) {
            return Err(invalid(
                "paired TP2 requires the verified Hunyuan request edge",
            ));
        }
        if cfg.send || cfg.recv {
            if let Some(pp) = pp {
                if pp.getattr("world_size")?.extract::<usize>()? != 1 {
                    return Err(invalid(
                        "native KV transfer requires pipeline parallel size 1",
                    ));
                }
            }
        }
        if let Some(endpoint) = &connector {
            // Every raw provider hands an independent frame to KV.
            let owns = endpoint.get().owns_kv_tensors();
            if (cfg.send || cfg.recv || cfg.paired())
                && (endpoint.get().supports_raw_data() != owns
                    || owns
                        != (cfg.connector.as_deref() == Some("NixlConnector")
                            || cfg.fixed_endpoint())
                    || (owns && cfg.connector.as_deref() != Some(endpoint.get().provider_name())))
            {
                return Err(invalid(
                    "KV endpoint and owned raw tensor configuration disagree",
                ));
            }
            if cfg.fixed_endpoint() {
                let extra = required(config, "connector_config")?
                    .cast_into::<PyDict>()?
                    .copy()?;
                extra.del_item("type")?;
                let expected = Self::endpoint_config(config, input_groups, &extra, 0, None)?;
                endpoint.get().validate_pair(&expected)?;
            }
        }
        let binding = request_edge
            .map(|edge| {
                admission::Binding::new(
                    config.py(),
                    &edge,
                    &cfg,
                    connector
                        .as_ref()
                        .ok_or_else(|| invalid("missing activated cache endpoint"))?
                        .get(),
                    settings::flag(config, "per_sample_kv")?,
                    config,
                )
            })
            .transpose()?;
        if binding
            .as_ref()
            .and_then(admission::Binding::store)
            .is_some()
            && (groups.world.size != 1
                || groups.tp.size != 1
                || groups.cfg.size != 1
                || groups.sp.size != 1)
        {
            return Err(invalid(
                "Store cache requires a single local rank per stage",
            ));
        }
        Ok(Self(Arc::new(Session {
            cfg,
            binding,
            groups,
            endpoint: connector,
            state: Mutex::default(),
            changed: Condvar::new(),
        })))
    }

    #[getter]
    fn config<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.0.cfg.snapshot(py)
    }

    /// Inspect the initialized cache owner. Prompt-only routes and
    /// standalone stage-payload endpoints have no KV claim to report.
    fn request_report<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.0.check()?;
        let cfg = &self.0.cfg;
        if !cfg.send && !cfg.recv {
            return Ok(None);
        }
        let binding = self
            .0
            .binding
            .as_ref()
            .ok_or_else(|| invalid("missing KV request activation"))?;
        let endpoint = self.0.endpoint()?;
        let scope = cfg
            .scope
            .as_deref()
            .filter(|v| !v.is_empty())
            .ok_or_else(|| invalid("request KV requires a deployment scope"))?;
        let ((from, to), local) = cfg
            .source
            .zip(cfg.target)
            .zip(cfg.stage)
            .ok_or_else(|| invalid("missing request KV stage"))?;
        let identity = endpoint
            .payload_identity(py, (from, to), local, scope)?
            .ok_or_else(|| invalid("unverified request KV provider"))?;
        if binding.identity != identity {
            return Err(failed("live KV endpoint changed after activation"));
        }
        let out = PyDict::new(py);
        out.set_item("edge", &binding.edge)?;
        let (source_tp, target_tp, rank) = cfg.topo.sizes();
        out.set_item("stage", local)?;
        out.set_item("source", from)?;
        out.set_item("target", to)?;
        out.set_item("source_tp", source_tp)?;
        out.set_item("target_tp", target_tp)?;
        out.set_item("rank", rank)?;
        out.set_item("role", cfg.role.as_deref())?;
        out.set_item("send", cfg.send)?;
        out.set_item("receive", cfg.recv)?;
        out.set_item("collector", cfg.collector)?;
        out.set_item("scope", scope)?;
        out.set_item("provider", endpoint.provider_name())?;
        out.set_item("identity", identity)?;
        if let Some(link) = binding.store() {
            link.report(&out)?;
        }
        #[cfg(feature = "control-zmq")]
        if cfg.send && endpoint.provider_name() == "NixlConnector" {
            out.set_item("contact", endpoint.get_connection_info(py)?)?;
        }
        #[cfg(feature = "control-zmq")]
        if cfg.tp_pair {
            let info = endpoint.get_connection_info(py)?;
            let contact = PyDict::new(py);
            for key in ["host", "zmq_port", "incarnation"] {
                contact.set_item(key, required(&info, key)?)?;
            }
            out.set_item("contact", contact)?;
        }
        Ok(Some(out))
    }

    #[cfg(feature = "control-zmq")]
    #[staticmethod]
    fn _cache_pair_declaration(
        config: &Bound<'_, PyDict>,
        stage: u32,
        rank: u32,
    ) -> PyResult<(String, String, u16)> {
        let settings = Settings::parse(config, false, rank as usize, 2)?;
        let role = if settings.send { "sender" } else { "receiver" };
        if !settings.tp_pair
            || settings.stage != Some(stage)
            || settings.role.as_deref() != Some(role)
        {
            return Err(invalid(
                "expected one resolved direction for a paired TP2 cache",
            ));
        }
        stage::preflight_pair(&settings, config, None)?;
        let extra = required(config, "connector_config")?.cast_into::<PyDict>()?;
        NativeEndpoint::projected_cache_pair(&extra, stage, rank)
    }

    #[staticmethod]
    fn _store_cache_declaration(
        config: &Bound<'_, PyDict>,
        stage: u32,
    ) -> PyResult<store::Description> {
        Ok(store::Profile::parse(config, stage, None)?.describe())
    }

    /// Install peers only after the controller has every startup receipt.
    fn authorize_cache_pair(&self, py: Python<'_>, peers: &Bound<'_, PyList>) -> PyResult<usize> {
        self.0.check()?;
        let cfg = &self.0.cfg;
        let binding = self
            .0
            .binding
            .as_ref()
            .filter(|binding| {
                cfg.tp_pair && peers.len() == 2 || binding.store().is_some() && peers.len() == 1
            })
            .ok_or_else(|| invalid("missing verified cache cohort"))?;
        let rank = cfg.topo.sizes().2;
        let peer = peers.get_item(rank)?.cast_into::<PyDict>()?;
        if settings::integer(&required(&peer, "rank")?)? as usize != rank
            || settings::integer(&required(&peer, "stage")?)? != cfg.send as u32
            || required(&peer, "identity")?.extract::<&str>()? != binding.identity
            || required(&peer, "edge")?.extract::<&str>()? != binding.edge
        {
            return Err(invalid("paired cache cohort disagrees with local binding"));
        }
        if let Some(link) = binding.store() {
            link.authorize(&peer)?;
            return Ok(rank);
        }
        #[cfg(feature = "control-zmq")]
        {
            let contact = required(&peer, "contact")?.cast_into::<PyDict>()?;
            let endpoint = self.0.endpoint()?;
            endpoint.authorize_cache(
                py,
                required(&contact, "host")?.extract()?,
                required(&contact, "zmq_port")?.extract()?,
                required(&contact, "incarnation")?.extract()?,
            )?;
            Ok(rank)
        }
        #[cfg(not(feature = "control-zmq"))]
        {
            let _ = py;
            Err(invalid("paired cache requires control-zmq"))
        }
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(edge,identity,request,samples,companions,contact=None,store=None))]
    fn _issue_cache<'py>(
        py: Python<'py>,
        edge: &RequestEdge,
        identity: String,
        request: String,
        samples: Vec<(String, String)>,
        companions: std::collections::BTreeMap<String, (String, String)>,
        contact: Option<(String, u16)>,
        store: Option<store::Peers>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        admission::issue(
            py, edge, identity, request, samples, companions, contact, store,
        )
    }

    fn register_cache_stream(&self, request: &str, stream: &str) -> PyResult<()> {
        self.0.register(request, stream)
    }

    fn release_cache_streams(&self, py: Python<'_>, streams: Vec<String>) -> PyResult<usize> {
        self.0.release(py, streams)
    }

    fn stage_transfer(
        &self,
        config: &Bound<'_, PyAny>,
        groups: &Bound<'_, PyDict>,
    ) -> PyResult<StageTransfer> {
        StageTransfer::open(self.0.clone(), config, groups)
    }

    #[getter]
    fn tp_topology<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let v = namespace(py)?;
        let (a, b, r) = self.0.cfg.topo.sizes();
        v.setattr("source_tp_size", a)?;
        v.setattr("target_tp_size", b)?;
        v.setattr("local_rank", r)?;
        Ok(v)
    }

    /// Project a shared KV edge once, before creating a listener. Payload-only
    /// stages advertise their actual bind port independently of cache ports.
    #[staticmethod]
    #[pyo3(signature=(config, groups, extra, replica_id, *, stage_config=None))]
    fn endpoint_config<'py>(
        config: &Bound<'py, PyDict>,
        groups: &Bound<'py, PyDict>,
        extra: &Bound<'py, PyDict>,
        replica_id: u32,
        stage_config: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let pipeline = groups.get_item("pp")?.filter(|v| !v.is_none());
        let groups = Groups::read(groups)?;
        let settings = Settings::parse(config, false, groups.tp.rank, groups.tp.size)?;
        if settings.registered_read() || settings.tp_pair {
            if let Some(group) = pipeline {
                if group.getattr("world_size")?.extract::<usize>()? != 1 {
                    return Err(invalid("device READ requires one pipeline rank"));
                }
            }
        }
        let name = settings
            .connector
            .as_deref()
            .ok_or_else(|| invalid("missing KV transfer connector"))?;
        let (senders, receivers, rank) = settings.topo.sizes();
        settings.validate_groups(&groups)?;
        if settings.fixed_endpoint() {
            stage::preflight_pair(&settings, config, stage_config)?;
        }
        let cache = settings.send || settings.recv;
        if cache && (senders.max(receivers) > 64 || settings.source.is_some_and(|s| s >= 16)) {
            return Err(invalid(
                "KV rank or source stage overlaps the next port range",
            ));
        }
        let role = if settings.send {
            Some("sender")
        } else if settings.recv {
            Some("receiver")
        } else {
            settings.role.as_deref()
        };
        let resolved = crate::provider::resolve_native_spec(
            name,
            extra,
            settings.stage,
            role,
            settings.source,
            settings.target,
            Some(if cache {
                "kv_transfer"
            } else {
                "stage_payload"
            }),
            rank as u32,
            replica_id,
            true,
        )?;
        if settings.send {
            let port = required(&resolved, "zmq_port")?.extract::<u16>()?;
            // Validate the entire sending TP range, including remote ranks,
            // before any of the workers attempts to bind.
            omni_connector_runtime::kv::rank_port(port, senders - 1 - rank).map_err(invalid)?;
        }
        Ok(resolved)
    }

    #[getter]
    fn connector(&self, py: Python<'_>) -> Option<Py<NativeEndpoint>> {
        self.0.check().ok()?;
        self.0.endpoint.as_ref().map(|e| e.clone_ref(py))
    }

    #[getter(get_connector)]
    fn legacy_connector(&self, py: Python<'_>) -> Option<Py<NativeEndpoint>> {
        self.connector(py)
    }

    #[getter]
    fn send_stages(&self) -> Stages {
        let cfg = &self.0.cfg;
        (
            cfg.source.map(|s| s.to_string()),
            cfg.target.map(|s| s.to_string()),
        )
    }
    #[getter]
    fn recv_stages(&self) -> Stages {
        let cfg = &self.0.cfg;
        (
            cfg.source.map(|s| s.to_string()),
            cfg.stage.map(|s| s.to_string()),
        )
    }

    #[pyo3(signature=(sender_info, sender_stage_id=None))]
    fn _resolve_sender_info<'py>(
        &self,
        py: Python<'py>,
        sender_info: Option<&Bound<'py, PyDict>>,
        sender_stage_id: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.0.check()?;
        let stage = sender_stage_id
            .map(settings::integer)
            .transpose()?
            .or(self.0.cfg.source);
        let Some(address) = Address::resolve(sender_info, stage)? else {
            return Ok(None);
        };
        let out = PyDict::new(py);
        out.set_item("host", address.host)?;
        out.set_item("zmq_port", address.port)?;
        Ok(Some(out))
    }

    #[pyo3(signature=(sender_info, sender_stage_id=None))]
    fn update_sender_info(
        &self,
        sender_info: Option<&Bound<'_, PyDict>>,
        sender_stage_id: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        self.0.check()?;
        let stage = sender_stage_id
            .map(settings::integer)
            .transpose()?
            .or(self.0.cfg.source);
        let addr = Address::resolve(sender_info, stage)?;
        self.0.check_read_address(addr.as_ref())?;
        self.0.state.lock().unwrap().address = addr;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(finished_reqs,kv_caches,block_size,cache_dtype,request_id_resolver=None,*,request_id_sources=None))]
    fn handle_finished_requests_kv_transfer(
        &self,
        py: Python<'_>,
        finished_reqs: &Bound<'_, PyDict>,
        kv_caches: &Bound<'_, PyAny>,
        block_size: usize,
        cache_dtype: &str,
        request_id_resolver: Option<&Bound<'_, PyAny>>,
        request_id_sources: Option<&Bound<'_, PyTuple>>,
    ) -> PyResult<Vec<String>> {
        let sources = if request_id_resolver.is_some() {
            Err(invalid(
                "custom KV request_id_resolver is unsupported in rust_full",
            ))
        } else {
            Ok(request_id_sources)
        };
        let (successful, failures) = self.0.send(
            py,
            finished_reqs,
            kv_caches,
            block_size,
            cache_dtype,
            sources,
        )?;
        if !failures.is_empty() {
            let ty = py
                .import("vllm_omni.distributed.omni_connectors.kv_transfer_manager")?
                .getattr("KVTransferBatchError")?;
            return Err(PyErr::from_value(ty.call1((successful, failures))?));
        }
        Ok(successful)
    }

    /// A TP collective. Every sender rank must enter once in the same
    /// order even with no local rows. Divergent cohorts are fatal before
    /// publication. Definite row failures retain independent outcomes.
    #[pyo3(signature=(finished_reqs,kv_caches,block_size,cache_dtype,*,request_id_sources=None))]
    fn send_outcomes(
        &self,
        py: Python<'_>,
        finished_reqs: &Bound<'_, PyDict>,
        kv_caches: &Bound<'_, PyAny>,
        block_size: usize,
        cache_dtype: &str,
        request_id_sources: Option<&Bound<'_, PyTuple>>,
    ) -> PyResult<send::Outcomes> {
        self.0.send(
            py,
            finished_reqs,
            kv_caches,
            block_size,
            cache_dtype,
            Ok(request_id_sources),
        )
    }

    #[pyo3(signature=(request_id,target_device=None,*,sender_info=None,timeout=None))]
    fn receive_kv_cache_for_request(
        &self,
        py: Python<'_>,
        request_id: &str,
        target_device: Option<&Bound<'_, PyAny>>,
        sender_info: Option<&Bound<'_, PyDict>>,
        timeout: Option<f64>,
    ) -> PyResult<Receipt> {
        self.0.check()?;
        self.0.detached_api()?;
        if !self.0.cfg.recv || request::dummy(request_id) {
            return Ok((None, 0));
        }
        let end = deadline(
            timeout
                .map(duration)
                .transpose()?
                .unwrap_or(self.0.cfg.timeout),
        )?;
        let mut flight = self
            .0
            .begin(request_id)
            .map_err(|e| terminal(py, request_id, e))?;
        let result = (|| {
            flight.check()?;
            let receipt = self
                .0
                .one(py, request_id, target_device, sender_info, end)?;
            flight.check()?;
            flight.settle();
            Ok::<_, PyErr>(receipt)
        })();
        result.map_err(|e| terminal(py, request_id, e))
    }

    fn apply_kv_cache_to_request(
        &self,
        req: &Bound<'_, PyAny>,
        data: &Bound<'_, PyDict>,
    ) -> PyResult<()> {
        self.0.check()?;
        self.0.detached_api()?;
        request::apply_single(req, data)
    }

    #[pyo3(signature=(req,target_device=None))]
    fn receive_kv_cache(
        &self,
        req: &Bound<'_, PyAny>,
        target_device: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        self.0.receive(req, None, target_device, false, false)
    }

    #[pyo3(signature=(req,cfg_kv_collect_func=None,target_device=None))]
    fn receive_multi_kv_cache(
        &self,
        req: &Bound<'_, PyAny>,
        cfg_kv_collect_func: Option<&Bound<'_, PyAny>>,
        target_device: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        self.0
            .receive(req, cfg_kv_collect_func, target_device, true, false)
    }

    #[pyo3(signature=(req,cfg_kv_collect_func=None,target_device=None))]
    fn receive_multi_kv_cache_distributed(
        &self,
        req: &Bound<'_, PyAny>,
        cfg_kv_collect_func: Option<&Bound<'_, PyAny>>,
        target_device: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        self.0
            .receive(req, cfg_kv_collect_func, target_device, true, true)
    }

    #[pyo3(signature=(req,target_device=None))]
    fn consume_and_distribute_kv_cache(
        &self,
        req: &Bound<'_, PyAny>,
        target_device: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        self.0.receive(req, None, target_device, true, true)
    }

    #[pyo3(signature=(kv_prefetch_job, target_device=None))]
    fn start_prefetch(
        &self,
        py: Python<'_>,
        kv_prefetch_job: Option<&Bound<'_, PyDict>>,
        target_device: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        self.0.start(py, kv_prefetch_job, target_device)
    }

    fn consume_prefetched_kv(&self, req: &Bound<'_, PyAny>) -> PyResult<Receipt> {
        self.0.detached_api()?;
        let Some(id) = request::id(req)? else {
            return Ok((None, 0));
        };
        let mut flight = self.0.begin(&id).map_err(|e| terminal(req.py(), &id, e))?;
        let result = (|| {
            flight.check()?;
            let receipt = self
                .0
                .consume(req.py(), &id, None, None)?
                .unwrap_or((None, 0));
            flight.check()?;
            flight.settle();
            Ok::<_, PyErr>(receipt)
        })();
        result.map_err(|e| terminal(req.py(), &id, e))
    }

    #[pyo3(signature=(timeout=None))]
    fn wait_prefetch(&self, py: Python<'_>, timeout: Option<f64>) -> PyResult<bool> {
        Ok(self.0.wait(py, timeout.map(duration).transpose()?))
    }

    fn shutdown_prefetch(&self, py: Python<'_>) {
        self.0.stop(py, false);
    }

    fn abort_requests(&self, ids: &Bound<'_, PyAny>) -> PyResult<()> {
        let ids = ids
            .try_iter()?
            .map(|id| id?.extract::<String>())
            .collect::<PyResult<HashSet<_>>>()?;
        self.0.abort(&ids);
        Ok(())
    }

    fn close(&self, py: Python<'_>) -> PyResult<()> {
        self.0.stop(py, true);
        if let Some(e) = &self.0.endpoint {
            e.get().close(py)?;
        }
        Ok(())
    }

    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let values = {
            let mut s = self.0.state.lock().unwrap();
            s.settle_revocations();
            [
                ("sent", s.sent),
                ("cache_leases", s.outbox.len() as u64),
                ("receive_owners", s.receive_owners.len() as u64),
                ("failed_sends", s.failed_sends.len() as u64),
                ("claimed", s.claimed),
                ("decoded", s.decoded),
                ("misses", s.misses),
                ("errors", s.errors),
                ("prefetched", s.prefetched),
                ("pending", s.prefetch.is_some() as u64),
                (
                    "in_flight",
                    s.foreground.len() as u64
                        + u64::from(s.prefetch.as_ref().is_some_and(|p| p.running())),
                ),
                ("poisoned", s.poisoned.len() as u64),
                ("closed", s.closed as u64),
            ]
        };
        let dict = PyDict::new(py);
        if self.0.cfg.send {
            if let Some(endpoint) = &self.0.endpoint {
                endpoint.get().cache_metrics(py, &dict)?;
            }
        }
        if self.0.store_link().is_some() {
            let stats = self.0.state.lock().unwrap().store.stats();
            for (k, v) in stats {
                dict.set_item(k, v)?;
            }
        }
        for (k, v) in values {
            dict.set_item(k, v)?
        }
        Ok(dict)
    }
}
