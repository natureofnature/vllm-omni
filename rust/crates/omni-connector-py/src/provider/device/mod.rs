// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Registered-memory endpoints share a budget across producers, receivers,
//! pending work and resources retained after ambiguous SDK outcomes.

mod binary;
mod buffer;
pub(super) mod nixl;
pub(super) mod ordered;
pub(super) mod push;
pub(super) mod read;
pub(super) mod route;

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use std::sync::{Arc, Mutex};

use super::{Get, Put};
use omni_connector_shm::transfer::Deadline;
use pyo3::types::PyDict;
use std::time::Duration;

pub(in crate::provider) struct ReadOptions<'a> {
    pub deadline: Deadline,
    pub managed: bool,
    pub lease: Option<&'a Arc<super::ReadLease>>,
}

/// A registered direct endpoint. Every raw receive returns independent
/// storage, even if the caller outlives the SDK registration.
pub(in crate::provider) trait Registered: Send + Sync {
    fn put(&self, py: Python<'_>, key: &str, data: &Bound<'_, PyAny>) -> PyResult<Put>;
    fn get(
        &self,
        py: Python<'_>,
        key: &str,
        wire: &str,
        metadata: Option<&Bound<'_, PyDict>>,
        options: ReadOptions<'_>,
    ) -> PyResult<Get>;
    fn abandon(&self, key: &str);
    fn stop(&self);
    fn drain(&self, py: Python<'_>, budget: Duration) -> PyResult<bool>;
    fn cleanup(&self, key: &str, prefix: bool) -> PyResult<usize>;
    fn reap(&self);
    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>>;
    fn health(&self, py: Python<'_>, metrics: &Bound<'_, PyDict>) -> PyResult<()>;
    fn sender(&self) -> Option<(String, u16)> {
        None
    }
    fn pusher(&self) -> Option<&push::Push> {
        None
    }
    fn authorize_cache(
        &self,
        _py: Python<'_>,
        _host: &str,
        _port: u16,
        _epoch: &str,
    ) -> PyResult<()> {
        Err(PyRuntimeError::new_err("endpoint is not a paired cache"))
    }
    fn read_config(&self) -> Option<&read::Config> {
        None
    }
}

#[derive(Default, Clone, Copy)]
struct Usage {
    bytes: usize,
    entries: usize,
    unavailable_bytes: usize,
    unavailable_entries: usize,
}

struct Pool {
    budget: Usage,
    held: Mutex<Usage>,
}

impl Pool {
    fn new(bytes: usize, entries: usize) -> Arc<Self> {
        Arc::new(Self {
            budget: Usage {
                bytes,
                entries,
                ..Usage::default()
            },
            held: Mutex::default(),
        })
    }

    fn usage(&self) -> Usage {
        *self.held.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn reserve(self: &Arc<Self>, bytes: usize) -> PyResult<Reservation> {
        self.try_reserve(bytes)
            .ok_or_else(|| PyRuntimeError::new_err("registered memory capacity exhausted"))
    }

    fn try_reserve(self: &Arc<Self>, bytes: usize) -> Option<Reservation> {
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        if held.entries >= self.budget.entries || bytes > self.budget.bytes - held.bytes {
            return None;
        }
        held.bytes += bytes;
        held.entries += 1;
        Some(Reservation {
            pool: self.clone(),
            bytes,
            unavailable: false,
        })
    }
}

struct Reservation {
    pool: Arc<Pool>,
    bytes: usize,
    unavailable: bool,
}

impl Reservation {
    fn resume(&mut self) {
        if self.unavailable {
            let mut held = self.pool.held.lock().unwrap_or_else(|e| e.into_inner());
            held.unavailable_bytes -= self.bytes;
            held.unavailable_entries -= 1;
            self.unavailable = false;
        }
    }

    fn retain(&mut self) {
        if !self.unavailable {
            let mut held = self.pool.held.lock().unwrap_or_else(|e| e.into_inner());
            held.unavailable_bytes += self.bytes;
            held.unavailable_entries += 1;
            self.unavailable = true;
        }
    }

    fn shrink(&mut self, actual: usize) -> PyResult<()> {
        if actual > self.bytes {
            return Err(PyRuntimeError::new_err(
                "transfer exceeds its reserved bytes",
            ));
        }
        let mut held = self.pool.held.lock().unwrap_or_else(|e| e.into_inner());
        held.bytes -= self.bytes - actual;
        self.bytes = actual;
        Ok(())
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        let mut held = self.pool.held.lock().unwrap_or_else(|e| e.into_inner());
        held.bytes -= self.bytes;
        held.entries -= 1;
        if self.unavailable {
            held.unavailable_bytes -= self.bytes;
            held.unavailable_entries -= 1;
        }
    }
}

struct Buffers {
    tensors: Vec<Py<PyAny>>,
    reservation: Reservation,
}

impl Buffers {
    fn size(&self) -> usize {
        self.reservation.bytes
    }
}
