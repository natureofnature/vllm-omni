// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Isolated TP1 cache stores. A worker retains the client and immutable
//! publication through actual SDK return, even after abort or timeout.

use super::*;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::types::PyBool;

#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize)]
pub(crate) struct Limits {
    pub max_keys: usize,
    pub max_bytes: u64,
    pub ttl_ms: u64,
}

fn invalid() -> PyErr {
    PyValueError::new_err(
        "expected explicit experimental Store cache limits and a dedicated loopback service",
    )
}

fn loopback(address: &str) -> bool {
    address
        .strip_prefix("127.0.0.1:")
        .and_then(|port| port.parse::<u16>().ok())
        .is_some_and(|port| port > 0)
}

impl Limits {
    pub(in crate::provider) fn parse(
        extra: &Bound<'_, PyDict>,
        cfg: &Config,
    ) -> PyResult<Option<Self>> {
        let Some(raw) = extra.get_item("experimental_store_cache")? else {
            return Ok(None);
        };
        let local = match cfg {
            Config::Mooncake {
                host,
                master,
                metadata,
                proto,
                rdma,
                ..
            } => {
                host == "127.0.0.1"
                    && proto == "tcp"
                    && rdma.is_empty()
                    && loopback(master)
                    && metadata
                        .strip_prefix("http://")
                        .and_then(|s| s.strip_suffix("/metadata"))
                        .is_some_and(loopback)
            }
            Config::Yuanrong { host, .. } => host == "127.0.0.1",
        };
        let limits = raw.cast_into::<PyDict>().map_err(|_| invalid())?;
        if !local || limits.len() != 3 {
            return Err(invalid());
        }
        let number = |key: &str, max: u64| -> PyResult<u64> {
            limits
                .get_item(key)?
                .filter(|v| !v.is_instance_of::<PyBool>())
                .and_then(|v| v.extract().ok())
                .filter(|n| (1..=max).contains(n))
                .ok_or_else(invalid)
        };
        Ok(Some(Self {
            max_keys: number("max_keys", 65_536)? as usize,
            max_bytes: number("max_bytes", 1 << 40)?,
            ttl_ms: number("ttl_ms", 600_000)?,
        }))
    }
}

struct Reply(Mutex<Option<mpsc::Sender<PyResult<Put>>>>);

impl Waiter for Reply {
    fn wake(&self) {
        self.0.lock().unwrap().take();
    }
}

pub(super) struct Write {
    store: Arc<Store>,
    lease: Arc<ReadLease>,
    key: String,
    data: Py<PyBytes>,
    end: Duration,
    reply: Arc<Reply>,
}

impl Write {
    fn retire(&self) {
        let mut state = self.store.active.lock().unwrap();
        if state
            .cache_put
            .as_ref()
            .is_some_and(|(lease, _)| Arc::ptr_eq(lease, &self.lease))
        {
            state.cache_put = None;
        }
    }

    pub(super) fn run(self, py: Python<'_>) {
        let result = (|| {
            if monotonic()? >= self.end {
                return Err(PyRuntimeError::new_err(
                    "Store cache put expired before dispatch",
                ));
            }
            let _grant = self
                .lease
                .grant()
                .ok_or_else(|| PyRuntimeError::new_err("Store cache put cancelled"))?;
            let bytes = self.data.bind(py);
            if let Err(error) = self.store.client.put_bytes(py, &self.key, bytes) {
                self.store.record_failure(&error);
                self.store.errors.fetch_add(1, Relaxed);
                return Err(permanent(py, error));
            }
            Ok((true, bytes.as_bytes().len(), None))
        })();
        self.retire();
        if let Some(tx) = self.reply.0.lock().unwrap().take() {
            let _ = tx.send(result);
        }
    }
}

impl Drop for Write {
    fn drop(&mut self) {
        // Thread construction, start failure and unwinding cannot strand a slot.
        self.retire();
    }
}

impl Store {
    pub(in crate::provider) fn put_cache(
        self: &Arc<Self>,
        py: Python<'_>,
        key: String,
        data: Py<PyBytes>,
        lease: &Arc<ReadLease>,
        end: Duration,
    ) -> PyResult<Put> {
        let workers = self.workers().ok_or_else(invalid)?;
        let permit = workers
            .reserve(py)?
            .ok_or_else(|| PyRuntimeError::new_err("Store cache worker limit reached"))?;
        let (tx, rx) = mpsc::channel();
        let reply = Arc::new(Reply(Mutex::new(Some(tx))));
        if !lease.observe(&reply) {
            return Err(PyRuntimeError::new_err("Store cache admission cancelled"));
        }
        {
            let mut active = self.active.lock().unwrap();
            if active.closed || active.cache_put.is_some() {
                return Err(PyRuntimeError::new_err(
                    "Store cache write slot unavailable",
                ));
            }
            active.cache_put = Some((lease.clone(), end));
        }
        permit.write(
            py,
            Write {
                store: self.clone(),
                lease: lease.clone(),
                key,
                data,
                end,
                reply,
            },
        )?;
        let wait = end.saturating_sub(monotonic()?);
        let result = py.detach(move || rx.recv_timeout(wait));
        if monotonic()? >= end {
            // A stuck write can still commit. Stop admitting work and keep
            // the worker, client and bytes alive until it actually returns.
            self.stop();
            return Err(PyRuntimeError::new_err(
                "Store cache write timed out, endpoint stopped",
            ));
        }
        if lease.revoked() || self.active.lock().unwrap().closed {
            return Err(PyRuntimeError::new_err("Store cache write revoked"));
        }
        result.map_err(|_| PyRuntimeError::new_err("Store cache write interrupted"))?
    }
}
