// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! One admission order across both directions. Request epochs fence late
//! producers; the runtime additionally matches the entire wire stream and its
//! stable tag so an orchestrator release can happen long after retirement.

use super::{lock, Endpoint};
use crate::receiver::Receiver;
use omni_connector_runtime::{Id, Runtime};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use std::collections::{HashMap, HashSet};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{MutexGuard, TryLockError};
use std::time::Duration;

pub(super) fn tag(stream: &str) -> u64 {
    let mut hash = DefaultHasher::new();
    stream.hash(&mut hash);
    hash.finish()
}

pub(super) struct Active {
    pub stream: String,
    pub epoch: u64,
    pub cancelled: bool,
    pub producer: bool,
    release: bool,
}

#[derive(Default)]
pub(super) struct Registry {
    pub current: HashMap<String, Active>,
    // Names from the current model step that have not been re-admitted.
    // A replacement may itself be retired before the caller resumes.
    pub installing: Option<HashSet<String>>,
    // A replacement can precede completion of the previous output cohort.
    // Keep the old fence until its producer has stopped submitting work.
    pub retiring: HashMap<u64, (String, Active)>,
    pub releases: Vec<String>,
    pub sequence: u64,
    next_epoch: u64,
    // A scheduler notification can outlive successful transport retirement.
    // Keep only epochs with undrained notifications, never all past requests.
    signal_epochs: HashMap<String, u64>,
    pub stopping_senders: bool,
    pub closed: bool,
    pub fault: Option<String>,
}

impl Registry {
    pub fn check(&self) -> PyResult<()> {
        if let Some(reason) = &self.fault {
            Err(PyRuntimeError::new_err(format!(
                "rust_full endpoint quarantined: {reason}"
            )))
        } else if self.closed {
            Err(PyRuntimeError::new_err("rust_full endpoint is closed"))
        } else {
            Ok(())
        }
    }

    pub fn op(&self, stream: &str) -> PyResult<Id> {
        let sequence = self
            .sequence
            .checked_add(1)
            .ok_or_else(|| PyRuntimeError::new_err("endpoint sequence exhausted"))?;
        Ok((tag(stream), sequence))
    }

    pub fn activate(
        &mut self,
        engine: &Runtime,
        rx: &mut Receiver,
        req: &str,
        stream: &str,
        producer: bool,
    ) -> PyResult<u64> {
        self.check()?;
        if producer && self.stopping_senders {
            return Err(PyRuntimeError::new_err("rust_full producer has stopped"));
        }
        if let Some(active) = self.current.get_mut(req) {
            if active.stream == stream {
                if producer && active.cancelled {
                    return Err(PyRuntimeError::new_err("wire stream has been cancelled"));
                }
                active.producer |= producer;
                return Ok(active.epoch);
            }
        }
        if self.current.values().any(|a| a.stream == stream)
            || self.retiring.values().any(|(_, a)| a.stream == stream)
        {
            return Err(PyRuntimeError::new_err(
                "wire stream already belongs to a live admission",
            ));
        }
        self.next_epoch = self
            .next_epoch
            .checked_add(1)
            .ok_or_else(|| PyRuntimeError::new_err("endpoint epoch exhausted"))?;
        if let Some(mut old) = self.current.remove(req) {
            rx.retire(req);
            if !old.cancelled {
                engine.cancel(&old.stream, tag(&old.stream));
                old.cancelled = true;
            }
            if old.producer {
                self.retiring.insert(old.epoch, (req.to_owned(), old));
            } else {
                self.retire(engine, old);
            }
        }
        let epoch = self.next_epoch;
        self.signal_epochs.remove(req);
        if let Some(names) = self.installing.as_mut() {
            names.remove(req);
        }
        self.current.insert(
            req.to_owned(),
            Active {
                stream: stream.to_owned(),
                epoch,
                producer,
                cancelled: false,
                release: false,
            },
        );
        Ok(epoch)
    }

    fn retire(&mut self, engine: &Runtime, active: Active) {
        engine.retire(&active.stream, tag(&active.stream));
        if active.release {
            self.releases.push(active.stream);
        }
    }
}

impl Endpoint {
    /// The receiver may already have installed a successor while the old
    /// producer was encoding. Admit local output under the same registry
    /// lock as a wire send. An expired admission cancels its own stream but
    /// still needs to report that failure to the matching scheduler client.
    pub(crate) fn admit_signal(&self, req: &str, epoch: u64, failure: bool) -> bool {
        let mut state = lock(&self.registry);
        if state.closed
            || state.stopping_senders
            || !state.current.get(req).is_some_and(|active| {
                active.producer && active.epoch == epoch && (failure || !active.cancelled)
            })
        {
            return false;
        }
        state.signal_epochs.insert(req.to_owned(), epoch);
        true
    }

    /// Normal retirement preserves a pending notice. New receiver or
    /// producer admission revokes it, even if that successor already ended.
    pub(crate) fn consume_signal(&self, req: &str, epoch: u64, retain: bool) -> bool {
        let mut state = lock(&self.registry);
        if state.signal_epochs.get(req) != Some(&epoch) {
            return false;
        }
        if !retain {
            state.signal_epochs.remove(req);
        }
        true
    }

    // Detached producer mutations must stop waiting for torch once the
    // endpoint has been closed, even when a tensor operation remains stuck.
    fn open_receiver(&self) -> Option<MutexGuard<'_, Receiver>> {
        loop {
            if lock(&self.registry).closed {
                return None;
            }
            match self.receiver.try_lock() {
                Ok(guard) => return Some(guard),
                Err(TryLockError::Poisoned(error)) => return Some(error.into_inner()),
                Err(TryLockError::WouldBlock) => std::thread::sleep(Duration::from_millis(1)),
            }
        }
    }

    /// Producer-facing mutations are called detached. Lock order is always
    /// receive state -> registry -> runtime. No callback or I/O wait here.
    pub(crate) fn activate(&self, req: &str, stream: &str) -> PyResult<u64> {
        self.check_admission()?;
        let mut rx = self
            .open_receiver()
            .ok_or_else(|| PyRuntimeError::new_err("rust_full endpoint is closed"))?;
        let mut registry = lock(&self.registry);
        self.check_hosts()?;
        registry.activate(&self.engine, &mut rx, req, stream, true)
    }

    pub(crate) fn cancel(&self, req: &str, epoch: u64) -> PyResult<bool> {
        let Some(mut rx) = self.open_receiver() else {
            return Ok(false);
        };
        let mut registry = lock(&self.registry);
        let Some(active) = registry.current.get_mut(req).filter(|a| a.epoch == epoch) else {
            return Ok(false);
        };
        if active.cancelled {
            return Ok(false);
        }
        active.cancelled = true;
        rx.withdraw(req);
        self.engine.cancel(&active.stream, tag(&active.stream));
        Ok(true)
    }

    pub(crate) fn retire(&self, req: &str, epoch: u64) -> PyResult<bool> {
        let Some(mut rx) = self.open_receiver() else {
            return Ok(false);
        };
        let mut registry = lock(&self.registry);
        if registry.current.get(req).is_some_and(|a| a.epoch == epoch) {
            let active = registry.current.remove(req).unwrap();
            if rx.retire(req).is_some() && !active.cancelled {
                self.engine.cancel(&active.stream, tag(&active.stream));
            }
            registry.retire(&self.engine, active);
        } else if registry
            .retiring
            .get(&epoch)
            .is_some_and(|(id, _)| id == req)
        {
            let (_, active) = registry.retiring.remove(&epoch).unwrap();
            registry.retire(&self.engine, active);
        } else {
            return Ok(false);
        }
        Ok(true)
    }

    /// Background cleanup is independent of the already-committed caller.
    /// Keep failed keys for retry and expose every failed attempt. Explicit
    /// release_stream still reports its own physical cleanup errors.
    pub(crate) fn flush_releases(&self, py: Python<'_>) -> PyResult<()> {
        let work = std::mem::take(&mut lock(&self.registry).releases);
        if !work.is_empty() {
            py.detach(|| {
                let mut pending = Vec::new();
                for stream in work {
                    if self.engine.cleanup(&stream, tag(&stream)).is_err() {
                        pending.push(stream);
                    }
                }
                if !pending.is_empty() {
                    self.stats
                        .cleanup_errors
                        .fetch_add(pending.len() as u64, Relaxed);
                    let mut state = lock(&self.registry);
                    if !state.closed {
                        state.releases.extend(pending);
                    }
                }
            });
        }
        Ok(())
    }

    pub(super) fn release_stream(&self, py: Python<'_>, stream: &str) -> PyResult<usize> {
        {
            let mut registry = lock(&self.registry);
            registry.check()?;
            let Registry {
                current, retiring, ..
            } = &mut *registry;
            if let Some(active) = current
                .values_mut()
                .chain(retiring.values_mut().map(|(_, a)| a))
                .find(|a| a.stream == stream)
            {
                active.release = true;
                return Ok(0);
            }
        }
        let result = py.detach(|| self.engine.cleanup(stream, tag(stream)))?;
        lock(&self.registry).releases.retain(|s| s != stream);
        Ok(result)
    }
}

impl Endpoint {
    pub(crate) fn prewarmed(&self, req: &str) -> PyResult<Option<(u64, String, usize, bool)>> {
        self.check_admission()?;
        let Some(rx) = self.open_receiver() else {
            return Ok(None);
        };
        let Some((client, skip)) = rx.terminal(req) else {
            return Ok(None);
        };
        let mut registry = lock(&self.registry);
        self.check_hosts()?;
        registry.check()?;
        if registry.stopping_senders {
            return Ok(None);
        }
        let Some(active) = registry
            .current
            .get_mut(req)
            .filter(|a| !a.producer && !a.cancelled)
        else {
            return Ok(None);
        };
        active.producer = true;
        Ok(Some((
            active.epoch,
            active.stream.clone(),
            usize::try_from(client).unwrap_or_default(),
            skip,
        )))
    }

    pub(crate) fn cancel_receiver(&self, req: &str) -> PyResult<bool> {
        let Some(mut rx) = self.open_receiver() else {
            return Ok(false);
        };
        let mut registry = lock(&self.registry);
        if !registry.current.get(req).is_some_and(|a| !a.producer) {
            return Ok(false);
        }
        let active = registry.current.remove(req).unwrap();
        rx.retire(req);
        if !active.cancelled {
            self.engine.cancel(&active.stream, tag(&active.stream));
        }
        registry.retire(&self.engine, active);
        Ok(true)
    }
}
