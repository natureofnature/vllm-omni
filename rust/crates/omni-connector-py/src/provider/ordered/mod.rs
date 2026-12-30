// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Ordered worker links. Parsing and vendor adapters are shared with
//! NativeEndpoint. This owner receives already encoded runtime frames.

mod host;
pub(super) mod identity;
mod lane;
mod shm;
pub(crate) use shm::DirectShm;

#[cfg(feature = "control-zmq")]
use super::device::push;
use super::spec::{resolve_native_spec, Kind, Spec};
use super::store::Config;
use host::Host;
use identity::Identity;
use lane::{Adapter, Lane};
use omni_connector_runtime::transport::{Claim, Error, Links, SendPermit, Transport};
use omni_connector_runtime::{Request, Runtime, SendBytes, Shutdown};
use omni_connector_shm::ShmBackend;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict};
use std::io;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

const STARTUP: Duration = Duration::from_secs(30);

impl super::NativeEndpoint {
    pub(crate) fn store_cache_profile(
        name: &str,
        extra: &Bound<'_, PyDict>,
        stage: u32,
        owner: Option<&Self>,
    ) -> PyResult<(String, String, super::StoreLimits)> {
        let invalid = || PyValueError::new_err("invalid or mismatched Store cache profile");
        let spec = Spec::parse(name, extra)?;
        let Kind::Store(config) = &spec.kind else {
            return Err(invalid());
        };
        let scope = spec
            .scope
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(invalid)?;
        let limits = super::StoreLimits::parse(extra, config)?.ok_or_else(invalid)?;
        let identity = Identity::new(name, 0, 1, scope, &spec, extra)?;
        if identity.credentials || spec.stage.is_some_and(|id| id != stage) {
            return Err(invalid());
        }
        if let Some(endpoint) = owner {
            let live = endpoint.lease(extra.py())?;
            let super::Provider::Store(store) = &*live else {
                return Err(invalid());
            };
            if !store.matches(config, limits) || endpoint.stage_id != i64::from(stage) {
                return Err(invalid());
            }
        }
        Ok((identity.shared, identity.local, limits))
    }

    /// Measure the effective provider contract on the endpoint owning
    /// the I/O. A device handoff carries its exact peer separately.
    pub(crate) fn payload_identity(
        &self,
        py: Python<'_>,
        edge: (u32, u32),
        local: u32,
        scope: &str,
    ) -> PyResult<Option<String>> {
        let extra = self.config.bind(py);
        let spec = Spec::parse(&self.name, extra)?;
        if spec.stage.is_some_and(|s| s != local) || spec.scope.as_deref() != Some(scope) {
            return Err(PyValueError::new_err(
                "diffusion endpoint scope or stage mismatch",
            ));
        }
        #[cfg(feature = "control-zmq")]
        if let Kind::Nixl(cfg) = &spec.kind {
            let live = self.get_connection_info(py)?;
            if local == edge.0 {
                let host = live
                    .get_item("host")?
                    .and_then(|v| v.extract::<String>().ok());
                let port = live
                    .get_item("zmq_port")?
                    .and_then(|v| v.extract::<u16>().ok());
                if host
                    .as_deref()
                    .is_none_or(|h| matches!(h, "" | "auto" | "0.0.0.0" | "*" | "::"))
                    || !port.is_some_and(|p| p > 0)
                {
                    return Err(PyValueError::new_err("missing bound diffusion NIXL source"));
                }
            }
            return Ok(Some(Identity::direct_nixl(
                edge,
                scope,
                &cfg.backends,
                cfg.max_payload,
            )));
        }
        #[cfg(feature = "control-zmq")]
        if let Some(pair) = self.cache_pair() {
            if edge != (0, 1) {
                return Err(PyValueError::new_err("unexpected TP cache edge"));
            }
            self.validate_pair(extra)?;
            return Ok(Some(pair.identity.clone()));
        }
        if !matches!(spec.kind, Kind::Shm | Kind::Store(_)) {
            return Ok(None);
        }
        Ok(Some(
            Identity::new(&self.name, edge.0, edge.1, scope, &spec, extra)?.shared,
        ))
    }

    /// Resolve a direct receiver's actual SHM or store settings with the
    /// same canonical identity used by ordered senders. NIXL verifies the
    /// sender's identity and incarnation through its control handshake.
    pub(crate) fn verify_ordered_provider(
        &self,
        py: Python<'_>,
        edge: (u32, u32),
        provider: (&str, &str),
        expected: &str,
    ) -> PyResult<()> {
        let (name, scope) = provider;
        if self.name != name
            || name == "NixlConnector"
            || self.payload_identity(py, edge, edge.1, scope)?.as_deref() != Some(expected)
        {
            return Err(PyValueError::new_err(
                "ordered diffusion provider identity mismatch",
            ));
        }
        Ok(())
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

struct Group {
    lanes: Vec<Arc<Lane>>,
    shutdown: Shutdown,
    fault: Arc<OnceLock<String>>,
}

impl Group {
    fn seal(&self, failure: Option<&str>) {
        for lane in &self.lanes {
            lane.seal(failure);
        }
    }

    /// Called detached. On a fatal host failure seal every direction and
    /// wake the event pump even when it has no outstanding receive credit.
    fn stop(&self, failure: &str) {
        let reason = self.fault.get_or_init(|| failure.to_owned());
        self.seal(Some(reason));
        self.shutdown.quarantine();
    }
}

struct Absent;

impl Transport for Absent {
    fn publish(
        &self,
        _: &Request,
        _: u32,
        _: &SendBytes,
        _: Option<Arc<SendPermit>>,
        _: &mut dyn FnMut(),
    ) -> Result<(), Error> {
        Err(Error::Permanent(io::Error::other(
            "stage has no outbound edge",
        )))
    }

    fn start_claim(&self, _: &Request, _: Option<usize>) -> Result<Claim, Error> {
        Err(Error::Permanent(io::Error::other(
            "stage has no inbound edge",
        )))
    }

    fn cleanup_generation(&self, _: &str, _: u64) -> io::Result<usize> {
        Ok(0)
    }
}

struct Route {
    source: u32,
    target: u32,
    #[cfg(feature = "control-zmq")]
    scope: String,
    direction: &'static str,
    name: String,
    atomic: bool,
    identity: Identity,
    lane: Option<Arc<Lane>>,
}

fn required<'py>(spec: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    spec.get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("missing ordered provider {key}")))
}

fn stage(spec: &Bound<'_, PyDict>, key: &str) -> PyResult<u32> {
    let value = required(spec, key)?;
    if !value.is_instance_of::<PyBool>() {
        if let Ok(n) = value.extract::<u32>() {
            return Ok(n);
        }
    }
    Err(PyValueError::new_err(format!(
        "invalid ordered provider {key}"
    )))
}

struct Routes {
    specs: Vec<(Route, Spec)>,
    #[cfg(feature = "control-zmq")]
    xgmi: bool,
    #[cfg(feature = "control-zmq")]
    paired: Option<Arc<push::Plan>>,
}

fn parse_routes(local: u32, scope: &str, specs: &Bound<'_, PyDict>) -> PyResult<Routes> {
    if scope.trim().is_empty() {
        return Err(PyValueError::new_err("ordered links require wakeup_scope"));
    }
    if specs.is_empty()
        || specs
            .keys()
            .iter()
            .any(|k| !matches!(k.extract::<&str>(), Ok("inbound" | "outbound")))
    {
        return Err(PyValueError::new_err(
            "expected inbound or outbound runtime_links",
        ));
    }
    let mut routes = Vec::new();
    #[cfg(feature = "control-zmq")]
    let mut projection = push::Projection::default();
    for (direction, sending) in [("inbound", false), ("outbound", true)] {
        let Some(route) = specs.get_item(direction)? else {
            continue;
        };
        let route = route.cast::<PyDict>()?;
        let name = required(route, "name")?.extract::<String>()?;
        let source = stage(route, "source")?;
        let target = stage(route, "target")?;
        if source.checked_add(1) != Some(target) || (if sending { source } else { target }) != local
        {
            return Err(PyValueError::new_err(
                "ordered provider must bind the adjacent local edge",
            ));
        }
        let extra = required(route, "extra")?.cast_into::<PyDict>()?;
        if extra.contains("paired_kv_layout")? || extra.contains("_paired_kv_rank")? {
            return Err(PyValueError::new_err(
                "paired TP cache cannot carry ordered worker payloads",
            ));
        }
        let spec = identity::claim(source, target, &name, &extra, sending)?;
        #[cfg(feature = "control-zmq")]
        let spec = {
            let mut spec = spec;
            if let Kind::Nixl(device) = &mut spec.kind {
                device.project_ordered(&extra, source, sending)?;
            }
            spec
        };
        if spec
            .scope
            .as_deref()
            .is_some_and(|declared| declared != scope)
        {
            return Err(PyValueError::new_err("ordered provider scope mismatch"));
        }
        let link = Route {
            source,
            target,
            #[cfg(feature = "control-zmq")]
            scope: scope.to_owned(),
            direction,
            identity: Identity::new(&name, source, target, scope, &spec, &extra)?,
            name,
            atomic: spec.atomic,
            lane: None,
        };
        #[cfg(feature = "control-zmq")]
        if let Kind::Push(device) = &spec.kind {
            projection.add(device, sending, (source, target), &link.identity.shared)?;
        }
        routes.push((link, spec));
    }
    #[cfg(feature = "control-zmq")]
    if let [(_, left), (_, right)] = routes.as_slice() {
        if let (Kind::Nixl(a), Kind::Nixl(b)) = (&left.kind, &right.kind) {
            a.check_disjoint(b)?;
        }
        if let (Kind::Read(a), Kind::Read(b)) = (&left.kind, &right.kind) {
            a.pairing(b)?;
        }
    }
    #[cfg(feature = "control-zmq")]
    let xgmi = {
        let count = routes
            .iter()
            .filter(|(_, spec)| matches!(&spec.kind, Kind::Read(cfg) if cfg.xgmi_hip.is_some()))
            .count();
        if count != 0 && (count != routes.len() || count != if local == 1 { 2 } else { 1 }) {
            return Err(PyValueError::new_err(
                "XGMI requires only the two supervised READ edges",
            ));
        }
        count != 0
    };
    Ok(Routes {
        #[cfg(feature = "control-zmq")]
        xgmi,
        specs: routes,
        #[cfg(feature = "control-zmq")]
        paired: projection.finish()?,
    })
}

#[pyfunction]
pub(super) fn describe_runtime_links<'py>(
    py: Python<'py>,
    local: u32,
    scope: &str,
    specs: &Bound<'_, PyDict>,
) -> PyResult<Bound<'py, PyDict>> {
    let routes: Vec<_> = parse_routes(local, scope, specs)?
        .specs
        .into_iter()
        .map(|(route, _)| route)
        .collect();
    report(py, &routes)
}

fn report<'py>(py: Python<'py>, routes: &[Route]) -> PyResult<Bound<'py, PyDict>> {
    let report = PyDict::new(py);
    for route in routes {
        let edge = PyDict::new(py);
        edge.set_item("source", route.source)?;
        edge.set_item("target", route.target)?;
        edge.set_item("name", &route.name)?;
        edge.set_item("atomic", route.atomic)?;
        edge.set_item("shared_sha256", &route.identity.shared)?;
        edge.set_item("local_sha256", &route.identity.local)?;
        edge.set_item("credentials_present", route.identity.credentials)?;
        if let Some(lane) = &route.lane {
            for (key, value) in lane.counters() {
                edge.set_item(key, value)?;
            }
            edge.set_item("failure", lane.failure())?;
            #[cfg(feature = "control-zmq")]
            if let Some(device) = lane.device.get() {
                device.add_metrics(py, &edge)?;
            }
            #[cfg(feature = "control-zmq")]
            if let Some((host, port, epoch)) = lane.device.get().and_then(|device| device.bound()) {
                let bound = PyDict::new(py);
                bound.set_item("host", host)?;
                bound.set_item("zmq_port", port)?;
                bound.set_item("source", route.source)?;
                bound.set_item("target", route.target)?;
                bound.set_item(
                    "purpose",
                    if route.direction == "inbound" {
                        "transfer_callback"
                    } else {
                        "request_forwarding"
                    },
                )?;
                bound.set_item("replica_id", 0)?;
                bound.set_item("rank", 0)?;
                bound.set_item("scope", &route.scope)?;
                bound.set_item("provider", &route.name)?;
                bound.set_item("incarnation", epoch)?;
                edge.set_item("bound", bound)?;
            }
        }
        report.set_item(route.direction, edge)?;
    }
    Ok(report)
}

pub(crate) struct Bindings {
    routes: Vec<Route>,
    group: Arc<Group>,
    hosts: Vec<Host>,
}

/// The guard owns the private runtime until the last startup check. It also
/// handles unwinding through a host constructor or a partial Thread.start.
struct Startup<'py> {
    py: Python<'py>,
    owners: Option<(Runtime, Bindings)>,
}

impl Startup<'_> {
    fn rollback(&mut self) -> bool {
        let Some((engine, bindings)) = self.owners.take() else {
            return true;
        };
        let start = Instant::now();
        let budget = Duration::from_secs(1);
        self.py.detach(|| {
            bindings.seal();
            engine.close(budget.saturating_sub(start.elapsed()));
        });
        // Thread.join releases the GIL internally. A wedged SDK still
        // owns its registered thread, client, group and ticket.
        let drained = bindings.join_hosts(self.py, budget.saturating_sub(start.elapsed()));
        self.py.detach(move || drop(engine));
        drained.unwrap_or(false)
    }
}

impl Drop for Startup<'_> {
    fn drop(&mut self) {
        self.rollback();
    }
}

impl Bindings {
    pub fn retained(&self) -> bool {
        #[cfg(feature = "control-zmq")]
        return self
            .group
            .lanes
            .iter()
            .any(|lane| lane.device.get().is_some_and(|device| device.retained()));
        #[cfg(not(feature = "control-zmq"))]
        false
    }
    pub fn open(
        py: Python<'_>,
        local: u32,
        scope: &str,
        slots: (usize, usize),
        specs: &Bound<'_, PyDict>,
        _mode: (bool, &str),
    ) -> PyResult<(Runtime, Self)> {
        let mut lanes = Vec::new();
        let mut routes = Vec::new();
        let mut clients = Vec::new();
        let mut shm: Option<(bool, bool, Arc<dyn Transport>)> = None;
        let mut links = Links::shared(Arc::new(Absent));
        let parsed = parse_routes(local, scope, specs)?;
        #[cfg(feature = "control-zmq")]
        if parsed.xgmi {
            if _mode != (true, if local == 2 { "generation" } else { "ar" }) {
                return Err(PyValueError::new_err(
                    "XGMI requires a streaming three-stage Omni worker",
                ));
            }
            crate::xgmi::open(local, scope)?;
        }
        #[cfg(feature = "control-zmq")]
        let mut previous_key = None;
        for (mut link, spec) in parsed.specs {
            let direction = link.direction;
            let sending = direction == "outbound";
            let source = link.source;
            let target = link.target;
            let mut sdk = |config| -> Arc<dyn Transport> {
                let lane = Lane::new(if sending { slots.0 } else { slots.1 });
                link.lane = Some(Arc::clone(&lane));
                lanes.push(Arc::clone(&lane));
                clients.push((
                    Arc::clone(&lane),
                    config,
                    format!("omni-sdk-{local}-{direction}"),
                ));
                Arc::new(Adapter {
                    lane,
                    source,
                    target,
                    sending,
                    name: link.name.clone(),
                    scope: scope.to_owned(),
                })
            };
            let adapter: Arc<dyn Transport> = match spec.kind {
                #[cfg(feature = "control-zmq")]
                Kind::Read(config) => {
                    let key = config.key()?;
                    if previous_key.as_ref() == Some(&key) {
                        return Err(PyValueError::new_err(
                            "ordered READ requires distinct per-edge credentials",
                        ));
                    }
                    let auth =
                        key.bind(&[b"omni.ordered.read.v1", link.identity.shared.as_bytes()]);
                    previous_key = Some(key);
                    sdk(host::Config::Read(config, auth))
                }
                #[cfg(feature = "control-zmq")]
                Kind::Push(_) => sdk(host::Config::Paired(
                    parsed.paired.clone().ok_or_else(|| {
                        PyValueError::new_err("missing paired transfer projection")
                    })?,
                    sending,
                )),
                #[cfg(feature = "control-zmq")]
                Kind::Nixl(config) => sdk(host::Config::Nixl(config, link.identity.shared.clone())),
                Kind::Shm => match &shm {
                    Some((mode, wake, owner)) if (*mode, *wake) == (spec.atomic, spec.wakeups) => {
                        Arc::clone(owner)
                    }
                    Some(_) => {
                        return Err(PyValueError::new_err(
                            "incompatible SHM modes on the same stage",
                        ))
                    }
                    None => {
                        let owner: Arc<dyn Transport> =
                            Arc::new(py.detach(|| {
                                ShmBackend::new(scope, local, spec.atomic, spec.wakeups)
                            })?);
                        shm = Some((spec.atomic, spec.wakeups, Arc::clone(&owner)));
                        owner
                    }
                },
                Kind::Store(config) => sdk(host::Config::Store(config)),
            };
            if sending {
                links.send = adapter;
            } else {
                links.recv = adapter;
            }
            routes.push(link);
        }

        // Install the weak stop signal before even constructing an SDK
        // thread. Nothing can submit work to this private, idle runtime
        // until every host is ready and startup validation succeeds.
        let engine = py.detach(|| Runtime::with_links(links, slots.0, slots.1))?;
        let group = Arc::new(Group {
            lanes,
            shutdown: engine.shutdown_handle(),
            fault: Arc::new(OnceLock::new()),
        });
        let bindings = Self {
            routes,
            group,
            hosts: Vec::new(),
        };
        let mut guard = Startup {
            py,
            owners: Some((engine, bindings)),
        };
        let start = Instant::now();
        let startup = (|| {
            let (engine, bindings) = guard.owners.as_mut().unwrap();
            for (lane, config, name) in clients {
                bindings.hosts.push(Host::new(
                    py,
                    lane,
                    Arc::clone(&bindings.group),
                    config,
                    name,
                )?);
            }
            for host in &bindings.hosts {
                host.start(py, STARTUP.saturating_sub(start.elapsed()))?;
            }
            bindings.check()?;
            if bindings.group.lanes.iter().any(|lane| lane.sealed()) || engine.is_stopped() {
                return Err(PyRuntimeError::new_err("store host stopped during startup"));
            }
            Ok(())
        })();
        match startup {
            Ok(()) => Ok(guard.owners.take().unwrap()),
            Err(error) => {
                if !guard.rollback() {
                    let note = "startup rollback quarantined an unfinished store SDK host";
                    let exception = error.value(py);
                    if exception.call_method1("add_note", (note,)).is_err() {
                        // CPython 3.10 has no BaseException.add_note.
                        let _ = exception.setattr("rollback_warning", note);
                    }
                }
                Err(error)
            }
        }
    }

    pub fn fault_signal(&self) -> Arc<OnceLock<String>> {
        Arc::clone(&self.group.fault)
    }

    pub fn check(&self) -> PyResult<()> {
        if let Some(fault) = self.group.fault.get() {
            return Err(PyRuntimeError::new_err(fault.clone()));
        }
        Ok(())
    }

    pub fn report<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        report(py, &self.routes)
    }

    #[cfg(feature = "control-zmq")]
    pub fn authorize(&self, py: Python<'_>, receipt: &Bound<'_, PyDict>) -> PyResult<()> {
        let mismatch = || PyValueError::new_err("unexpected ordered device receipt");
        let callback = match required(receipt, "purpose")?.extract::<&str>()? {
            "request_forwarding" => false,
            "transfer_callback" => true,
            _ => return Err(mismatch()),
        };
        let direction = if callback { "outbound" } else { "inbound" };
        let link = self
            .routes
            .iter()
            .find(|r| r.direction == direction)
            .ok_or_else(mismatch)?;
        if stage(receipt, "source")? != link.source
            || stage(receipt, "target")? != link.target
            || stage(receipt, "replica_id")? != 0
            || stage(receipt, "rank")? != 0
            || required(receipt, "scope")?.extract::<&str>()? != link.scope
            || required(receipt, "provider")?.extract::<&str>()? != link.name
        {
            return Err(mismatch());
        }
        let lane = link.lane.as_ref().ok_or_else(mismatch)?;
        let client = lane.device.get().ok_or_else(mismatch)?;
        if client.needs_callback() != callback {
            return Err(mismatch());
        }
        client.authorize(
            py,
            required(receipt, "host")?.extract()?,
            stage(receipt, "zmq_port")?
                .try_into()
                .map_err(|_| mismatch())?,
            required(receipt, "incarnation")?.extract()?,
        )
    }

    #[cfg(feature = "control-zmq")]
    pub fn require_peers(&self) -> PyResult<()> {
        for lane in &self.group.lanes {
            if let Some(device) = lane.device.get() {
                if !device.ready() || device.unavailable() {
                    return Err(PyRuntimeError::new_err(
                        "ordered device peer not authorized or unavailable",
                    ));
                }
            }
        }
        Ok(())
    }

    pub fn outbound_name(&self) -> &str {
        self.routes
            .iter()
            .find(|r| r.direction == "outbound")
            .map_or("unbound", |r| &r.name)
    }

    pub fn seal(&self) {
        self.group.seal(None);
    }

    pub fn ensure_not_current(&self, py: Python<'_>) -> PyResult<()> {
        for host in &self.hosts {
            host.ensure_not_current(py)?;
        }
        Ok(())
    }

    pub fn join(&self, py: Python<'_>, budget: Duration) -> PyResult<bool> {
        Ok(self.join_hosts(py, budget)? && self.group.fault.get().is_none())
    }

    fn join_hosts(&self, py: Python<'_>, budget: Duration) -> PyResult<bool> {
        let start = Instant::now();
        let mut drained = true;
        for host in &self.hosts {
            drained &= host.join(py, budget.saturating_sub(start.elapsed()))?;
        }
        Ok(drained)
    }
}

impl Drop for Bindings {
    fn drop(&mut self) {
        self.seal();
    }
}
