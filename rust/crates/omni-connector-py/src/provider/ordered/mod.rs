// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Ordered worker links. Parsing and vendor adapters are shared with
//! NativeEndpoint. This owner receives already encoded runtime frames.

mod host;
pub(super) mod identity;
mod lane;
mod shm;
pub(crate) use shm::DirectShm;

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

fn parse_routes(
    local: u32,
    scope: &str,
    specs: &Bound<'_, PyDict>,
) -> PyResult<Vec<(Route, Spec)>> {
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
        let spec = identity::claim(source, target, &name, &extra, sending)?;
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
            direction,
            identity: Identity::new(&name, source, target, scope, &spec, &extra)?,
            name,
            atomic: spec.atomic,
            lane: None,
        };
        routes.push((link, spec));
    }
    Ok(routes)
}

#[pyfunction]
pub(super) fn describe_runtime_links<'py>(
    py: Python<'py>,
    local: u32,
    scope: &str,
    specs: &Bound<'_, PyDict>,
) -> PyResult<Bound<'py, PyDict>> {
    let routes: Vec<_> = parse_routes(local, scope, specs)?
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
    pub fn open(
        py: Python<'_>,
        local: u32,
        scope: &str,
        slots: (usize, usize),
        specs: &Bound<'_, PyDict>,
    ) -> PyResult<(Runtime, Self)> {
        let mut lanes = Vec::new();
        let mut routes = Vec::new();
        let mut clients = Vec::new();
        let mut shm: Option<(bool, bool, Arc<dyn Transport>)> = None;
        let mut links = Links::shared(Arc::new(Absent));
        for (mut link, spec) in parse_routes(local, scope, specs)? {
            let direction = link.direction;
            let sending = direction == "outbound";
            let source = link.source;
            let target = link.target;
            let adapter: Arc<dyn Transport> = match spec.kind {
                #[cfg(feature = "control-zmq")]
                Kind::Nixl(_) => {
                    return Err(PyValueError::new_err("NIXL requires a direct endpoint"))
                }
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
                Kind::Store(config) => {
                    let separator = match config {
                        Config::Mooncake { .. } => '@',
                        Config::Yuanrong { .. } => ':',
                    };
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
                        separator,
                        scope: scope.to_owned(),
                    })
                }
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
