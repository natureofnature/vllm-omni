// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Native store keys, retries, payloads and operation lifetimes. Services
//! own eviction. Neither store consumes a key on read.

mod cache;
pub(super) mod sdk;
mod workers;

use super::{permanent, Get, Put};
use crate::codec;
pub(crate) use cache::Limits;
use omni_connector_runtime::kv::lease::{ReadLease, Waiter};
use omni_connector_shm::transfer::{monotonic, Deadline};
use pyo3::exceptions::{PyAttributeError, PyException, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyMemoryView};
pub(super) use sdk::Config;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{mpsc, Arc, Mutex, Weak};
use std::thread;
use std::time::Duration;
pub(super) use workers::Workers;

const ATTEMPTS: usize = 20;
const BACKOFF: Duration = Duration::from_millis(50);

fn sdk_contract_error(py: Python<'_>, error: &PyErr) -> bool {
    error.is_instance_of::<PyTypeError>(py) || error.is_instance_of::<PyAttributeError>(py)
}

fn decode(py: Python<'_>, raw: &Bound<'_, PyAny>) -> PyResult<(Py<PyAny>, usize)> {
    if let Ok(bytes) = raw.cast::<PyBytes>() {
        let bytes = bytes.as_bytes();
        return Ok((codec::decode(py, bytes)?, bytes.len()));
    }
    // A typed or multidimensional view reports elements in len(), not
    // bytes. Hold the same export across size measurement and decoding.
    let view = PyMemoryView::from(raw)?;
    let size = view.getattr("nbytes")?.extract()?;
    Ok((codec::decode_payload(py, view.as_any())?, size))
}

struct Read {
    logical: String,
    end: Deadline,
    lease: Option<Arc<ReadLease>>,
    reply: Mutex<Option<mpsc::Sender<PyResult<Get>>>>,
}

impl Waiter for Read {
    fn wake(&self) {
        self.reply.lock().unwrap().take();
    }
}

#[derive(Default)]
struct Active {
    closed: bool,
    cache_put: Option<(Arc<ReadLease>, Duration)>,
    reads: HashMap<String, Arc<Read>>,
    writes: HashSet<String>,
}

// Fields are dropped in declaration order. A closed endpoint reports
// drained only after SDK destruction and all interpreter joins complete.
// Workers can hold a fenced Store after Thread.start fails. The endpoint
// owns Workers; this backlink must not keep that pair alive on its own.
struct Retirement(Weak<Workers>);

impl Drop for Retirement {
    fn drop(&mut self) {
        if let Some(workers) = self.0.upgrade() {
            workers.retired();
        }
    }
}

pub(super) struct Store {
    pub(super) cache: Option<Limits>,
    client: sdk::Client,
    retirement: Retirement,
    active: Mutex<Active>,
    errors: AtomicU64,
    timeouts: AtomicU64,
    sdk_errors: AtomicU64,
    last_error: Mutex<Option<String>>,
}

impl Store {
    pub fn matches(&self, cfg: &Config, limits: Limits) -> bool {
        &self.client.config == cfg && self.cache == Some(limits)
    }

    pub fn open(
        py: Python<'_>,
        config: Config,
        workers: &Arc<Workers>,
        cache: Option<Limits>,
    ) -> PyResult<Arc<Self>> {
        Ok(Arc::new(Self {
            cache,
            client: sdk::Client::open(py, config)?,
            retirement: Retirement(Arc::downgrade(workers)),
            active: Mutex::default(),
            errors: AtomicU64::default(),
            timeouts: AtomicU64::default(),
            sdk_errors: AtomicU64::default(),
            last_error: Mutex::default(),
        }))
    }

    pub fn workers(&self) -> Option<Arc<Workers>> {
        self.retirement.0.upgrade()
    }

    fn record_failure(&self, error: &PyErr) {
        self.sdk_errors.fetch_add(1, Relaxed);
        let detail = error.to_string().chars().take(512).collect();
        *self.last_error.lock().unwrap() = Some(detail);
    }

    pub fn put(&self, py: Python<'_>, key: &str, bytes: &[u8], strict: bool) -> PyResult<Put> {
        {
            let mut active = self.active.lock().unwrap();
            // Reads are non-destructive and own their returned bytes.
            // A concurrent put is often what satisfies a waiting read.
            if active.closed || !active.writes.insert(key.to_owned()) {
                self.errors.fetch_add(1, Relaxed);
                return Ok((false, 0, None));
            }
        }
        let result = self.client.put(py, key, bytes);
        self.active.lock().unwrap().writes.remove(key);
        if let Err(error) = &result {
            self.record_failure(error);
        }
        match result {
            Ok(()) => Ok((true, bytes.len(), None)),
            Err(e) if strict || sdk_contract_error(py, &e) => {
                self.errors.fetch_add(1, Relaxed);
                Err(permanent(py, e))
            }
            Err(e) if !e.is_instance_of::<PyException>(py) => Err(e),
            _ => {
                self.errors.fetch_add(1, Relaxed);
                Ok((false, 0, None))
            }
        }
    }

    fn live(&self, key: &str, end: Deadline) -> PyResult<bool> {
        if let Some(limit) = end {
            if monotonic()? >= limit {
                return Ok(false);
            }
        }
        let active = self.active.lock().unwrap();
        Ok(active
            .reads
            .get(key)
            .is_some_and(|r| r.reply.lock().unwrap().is_some()))
    }

    fn fetch(&self, py: Python<'_>, key: &str, end: Deadline) -> PyResult<Get> {
        let Some(read) = self.active.lock().unwrap().reads.get(key).cloned() else {
            return Ok(None);
        };
        // A modern Yuanrong key wait is a budget for *starting* probes.
        // An RPC already in progress can outlive it; only an explicit
        // caller deadline stops waiting for that RPC.
        let (attempts, delay, until) = match self.client.key_wait_ms() {
            _ if self.cache.is_some() => (1, Duration::ZERO, None),
            Some(ms) if ms > 0 => (
                usize::MAX,
                Duration::from_millis(10),
                Some(monotonic()? + Duration::from_millis(ms.into())),
            ),
            _ if self.client.mooncake() => (ATTEMPTS, BACKOFF, None),
            _ => (1, Duration::ZERO, None),
        };
        for attempt in 0..attempts {
            if let Some(until) = until {
                if attempt > 0 && monotonic()? >= until {
                    break;
                }
            }
            if !self.live(key, end)? {
                break;
            }
            let mut grant = match &read.lease {
                Some(lease) => match lease.grant() {
                    Some(grant) => Some(grant),
                    None => break,
                },
                None => None,
            };
            let raw = self.client.get(py, key, end);
            // Release the probe before retry backoff and before checking
            // whether its caller has already withdrawn. Only an actual SDK
            // miss is evidence that this attempt consumed nothing.
            if matches!(raw, Ok(None)) {
                if let Some(grant) = grant.take() {
                    grant.miss();
                }
            }
            if let Err(error) = &raw {
                self.record_failure(error);
            }
            if !self.live(key, end)? {
                break;
            }
            match raw {
                Ok(Some(raw)) => {
                    if let Some(limits) = self.cache {
                        // The cache session verifies the generation, extent
                        // and checksum before decoding this packed frame.
                        let bytes = if let Ok(data) = raw.cast::<PyBytes>() {
                            data.clone()
                        } else {
                            let view = PyMemoryView::from(&raw)?;
                            if view.getattr("nbytes")?.extract::<u64>()? > limits.max_bytes {
                                return Err(permanent(py, "oversize Store cache buffer"));
                            }
                            view.call_method0("tobytes")?.cast_into::<PyBytes>()?
                        };
                        let n = bytes.as_bytes().len();
                        if n as u64 > limits.max_bytes {
                            return Err(permanent(py, "oversize Store cache frame"));
                        }
                        return Ok(Some((bytes.into_any().unbind(), n)));
                    }
                    let decoded = decode(py, &raw).map_err(|e| {
                        permanent(py, format!("invalid store payload for {key:?}: {e}"))
                    })?;
                    return Ok(Some(decoded));
                }
                Err(e) => {
                    if self.cache.is_some() || sdk_contract_error(py, &e) {
                        return Err(permanent(py, e));
                    }
                    if !self.client.mooncake() || !e.is_instance_of::<PyException>(py) {
                        return Err(e);
                    }
                }
                Ok(None) => {}
            }
            if attempt + 1 < attempts {
                let sleep = match end.into_iter().chain(until).min() {
                    Some(limit) => delay.min(limit.saturating_sub(monotonic()?)),
                    None => delay,
                };
                py.detach(|| thread::sleep(sleep));
            }
        }
        Ok(None)
    }

    fn retire(&self, key: &str) -> Option<mpsc::Sender<PyResult<Get>>> {
        self.active
            .lock()
            .unwrap()
            .reads
            .remove(key)?
            .reply
            .lock()
            .unwrap()
            .take()
    }

    fn read(
        self: &Arc<Self>,
        py: Python<'_>,
        logical: &str,
        key: &str,
        end: Deadline,
        lease: Option<&Arc<ReadLease>>,
    ) -> PyResult<Get> {
        let now = monotonic()?;
        if end.is_some_and(|limit| now >= limit) {
            return Ok(None);
        }
        let workers = self.workers();
        let admission = if let Some(limit) = end {
            let Some(workers) = workers.as_ref() else {
                return Ok(None);
            };
            let Some(permit) = workers.reserve(py)? else {
                return Ok(None);
            };
            Some((limit, permit))
        } else {
            None
        };
        let (tx, rx) = mpsc::channel();
        {
            let mut active = self.active.lock().unwrap();
            if active.closed || active.reads.contains_key(key) {
                return Ok(None);
            }
            let call = Arc::new(Read {
                logical: logical.to_owned(),
                end,
                lease: lease.cloned(),
                reply: Mutex::new(Some(tx)),
            });
            if lease.is_some_and(|l| !l.observe(&call)) {
                return Ok(None);
            }
            active.reads.insert(key.to_owned(), call);
        }
        let Some((limit, permit)) = admission else {
            // Keep the normal SDK path synchronous, without a worker hop.
            let result = self.fetch(py, key, None);
            return if self.retire(key).is_some() {
                result
            } else {
                Ok(None)
            };
        };

        // Both Mooncake and recent Yuanrong versions lack a per-get
        // deadline. A bounded, unqueued call retains the client and the
        // read slot until actual return, even after cancellation or close.
        permit.start(
            py,
            workers::Job {
                store: Arc::clone(self),
                key: key.to_owned(),
                end: limit,
            },
        )?;
        let wait = limit.saturating_sub(monotonic()?);
        let result = py.detach(move || rx.recv_timeout(wait));
        if monotonic()? >= limit {
            return Ok(None);
        }
        result.unwrap_or(Ok(None))
    }

    pub fn get(
        self: &Arc<Self>,
        py: Python<'_>,
        logical: &str,
        key: &str,
        end: Deadline,
        lease: Option<&Arc<ReadLease>>,
    ) -> PyResult<Get> {
        if self.cache.is_some() && lease.is_none() {
            return Err(permanent(
                py,
                "Store cache requires a native request admission",
            ));
        }
        let result = self.read(py, logical, key, end, lease);
        match &result {
            Ok(None) => {
                self.timeouts.fetch_add(1, Relaxed);
            }
            Err(_) => {
                self.errors.fetch_add(1, Relaxed);
            }
            _ => {}
        }
        result
    }

    pub fn abandon(&self, logical: &str) {
        let mut active = self.active.lock().unwrap();
        for read in active.reads.values_mut().filter(|r| r.logical == logical) {
            read.wake();
        }
    }

    pub fn stop(&self) {
        let mut active = self.active.lock().unwrap();
        active.closed = true;
        let wake = active.cache_put.as_ref().map(|(lease, _)| lease.revoke());
        for read in active.reads.values_mut() {
            read.wake();
        }
        drop(active);
        if let Some(wake) = wake {
            wake.notify();
        }
    }

    pub fn health(&self, metrics: &Bound<'_, PyDict>) -> PyResult<()> {
        self.client.health(metrics)?;
        metrics.set_item("errors", self.errors.load(Relaxed))?;
        metrics.set_item("timeouts", self.timeouts.load(Relaxed))?;
        metrics.set_item("sdk_errors", self.sdk_errors.load(Relaxed))?;
        let last_error = self.last_error.lock().unwrap().clone();
        metrics.set_item("last_sdk_error", last_error)?;
        let now = monotonic()?;
        let (reads, writes, abandoned, closed) = {
            let active = self.active.lock().unwrap();
            let abandoned = active
                .reads
                .values()
                .filter(|r| {
                    r.reply.lock().unwrap().is_none() || r.end.is_some_and(|limit| now >= limit)
                })
                .count();
            (
                active.reads.len(),
                active.writes.len() + usize::from(active.cache_put.is_some()),
                abandoned,
                active.closed
                    || active
                        .cache_put
                        .as_ref()
                        .is_some_and(|(_, end)| now >= *end),
            )
        };
        if self.cache.is_some() && closed {
            metrics.set_item("status", "unhealthy")?;
        }
        metrics.set_item("abandoned_reads", abandoned)?;
        metrics.set_item("outstanding_reads", reads)?;
        metrics.set_item("outstanding_writes", writes)
    }
}
