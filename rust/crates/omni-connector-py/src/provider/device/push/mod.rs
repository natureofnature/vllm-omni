// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Receiver-initiated pulls over a sender-side WRITE engine. Only the
//! SDK owner dispatches writes. The calling thread handles data staging.

pub(in crate::provider) mod cache;
mod config;
mod engine;
mod host;
mod ordered;
mod payload;
mod profile;
mod receive;

pub(crate) use super::buffer::OwnedBuffer;
pub(crate) use config::Config;
pub(in crate::provider) use ordered::{Plan, Projection};

use super::super::Put;
use host::Host;
use omni_connector_runtime::control::transfer::Offer;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::collections::HashMap;
use std::sync::{atomic::Ordering, Arc, Mutex};
use std::time::{Duration, Instant};

pub(crate) struct Push {
    host: Host,
    active: Mutex<HashMap<String, receive::Read>>,
}

impl Push {
    pub fn open(py: Python<'_>, config: Config) -> PyResult<Arc<Self>> {
        Ok(Arc::new(Self {
            host: Host::open(py, config)?,
            active: Mutex::default(),
        }))
    }

    pub(in crate::provider) fn config(&self) -> &Config {
        &self.host.service.cfg
    }

    pub(in crate::provider) fn withdraw(&self, offer: &Offer) -> bool {
        self.host.service.transfers.withdraw(offer)
    }

    pub(in crate::provider) fn publish(
        &self,
        py: Python<'_>,
        key: &str,
        data: &Bound<'_, PyAny>,
    ) -> PyResult<Option<Offer>> {
        self.host.check()?;
        let service = &self.host.service;
        let physical;
        let key = if let Some(cache) = &service.cfg.cache {
            if !self.ready(true) {
                return Err(PyValueError::new_err("paired KV peer not authorized"));
            }
            physical = cache.wire(key)?;
            &physical
        } else {
            key
        };
        if service.cfg.receiver.is_none() {
            return Err(PyValueError::new_err("no trusted receiver configured"));
        }
        let Some((lease, raw)) = self.host.memory()?.stage(py, &service.transfers, data)? else {
            return Ok(None);
        };
        match service
            .transfers
            .publish(key, raw, lease, Some(Instant::now() + service.cfg.ttl))
        {
            Ok(offer) => Ok(Some(offer)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    fn receipt<'py>(
        py: Python<'py>,
        offer: &Offer,
        contact: &config::Contact,
    ) -> PyResult<Bound<'py, PyDict>> {
        let data = PyDict::new(py);
        data.set_item("request_id", &offer.key)?;
        data.set_item("source_host", &contact.host)?;
        data.set_item("source_port", contact.port)?;
        data.set_item("producer_incarnation", &offer.producer)?;
        data.set_item("generation", &offer.generation)?;
        data.set_item("native_protocol", offer.protocol.name())?;
        data.set_item("sdk_sha256", offer.protocol.sdk_sha256())?;
        data.set_item("data_size", offer.size)?;
        data.set_item("is_fast_path", offer.raw)?;
        Ok(data)
    }
}
impl super::Registered for Push {
    fn get(
        &self,
        py: Python<'_>,
        key: &str,
        wire: &str,
        metadata: Option<&Bound<'_, PyDict>>,
        options: super::ReadOptions<'_>,
    ) -> PyResult<crate::provider::Get> {
        if let Some(cache) = &self.host.service.cfg.cache {
            if !self.ready(false) || metadata.is_some() {
                return Err(PyValueError::new_err(
                    "paired KV requires the verified rank peer",
                ));
            }
            return self.get_impl(py, key, &cache.wire(wire)?, None, options);
        }
        self.get_impl(py, key, wire, metadata, options)
    }
    fn abandon(&self, key: &str) {
        self.abandon_impl(key)
    }
    fn sender(&self) -> Option<(String, u16)> {
        self.host
            .service
            .cfg
            .sender
            .as_ref()
            .map(|peer| (peer.host.clone(), peer.port))
    }

    fn pusher(&self) -> Option<&Self> {
        Some(self)
    }

    fn put(&self, py: Python<'_>, key: &str, data: &Bound<'_, PyAny>) -> PyResult<Put> {
        let Some(offer) = self.publish(py, key, data)? else {
            return Ok((false, 0, None));
        };
        Ok((
            true,
            offer.size,
            Some(Self::receipt(py, &offer, &self.config().bind)?.unbind()),
        ))
    }

    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.host.check()?;
        let cfg = &self.host.service.cfg;
        let data = PyDict::new(py);
        data.set_item("host", &cfg.bind.host)?;
        data.set_item("zmq_port", cfg.bind.port)?;
        data.set_item("rpc_port", self.host.memory()?.port)?;
        data.set_item("can_put", cfg.receiver.is_some())?;
        if cfg.cache.is_some() {
            data.set_item("incarnation", self.host.service.transfers.incarnation())?;
        }
        Ok(data)
    }

    fn authorize_cache(&self, py: Python<'_>, host: &str, port: u16, epoch: &str) -> PyResult<()> {
        let cfg = &self.host.service.cfg;
        if cfg.cache.is_none() {
            return Err(PyValueError::new_err("missing paired KV contact"));
        }
        self.authorize(py, cfg.receiver.is_some(), host, port, epoch)
    }

    fn cleanup(&self, key: &str, prefix: bool) -> PyResult<usize> {
        self.host.check()?;
        if self.host.service.cfg.cache.is_some() {
            return Err(PyValueError::new_err(
                "paired KV cannot retire by key alone",
            ));
        }
        Ok(self.host.service.transfers.cleanup(key, prefix))
    }

    fn reap(&self) {
        if self.host.current() {
            self.host.service.transfers.reap();
        }
    }

    fn stop(&self) {
        self.host.stop();
    }

    fn drain(&self, py: Python<'_>, budget: Duration) -> PyResult<bool> {
        self.host.join(py, budget)
    }

    fn health(&self, py: Python<'_>, metrics: &Bound<'_, PyDict>) -> PyResult<()> {
        if !self.host.current() {
            return Err(PyRuntimeError::new_err(
                "transfer endpoint inherited across fork",
            ));
        }
        let srv = &self.host.service;
        let usage = srv.transfers.usage();
        let stats = srv.transfers.stats();
        if srv.failed.load(Ordering::Acquire) || stats.max_admissible == 0 {
            metrics.set_item("status", "unhealthy")?;
        } else if stats.quarantined > 0 || stats.reconciling > 0 {
            metrics.set_item("status", "degraded")?;
        }
        metrics.set_item("native_protocol", srv.cfg.protocol.name())?;
        metrics.set_item("sdk_sha256", srv.cfg.protocol.sdk_sha256())?;
        metrics.set_item("pending_requests", stats.published)?;
        metrics.set_item("awaiting_status", stats.awaiting_status)?;
        metrics.set_item("held_entries", usage.buffers)?;
        metrics.set_item("held_bytes", usage.reserved)?;
        metrics.set_item("payload_bytes", usage.payload)?;
        metrics.set_item("exposed", stats.exposed)?;
        metrics.set_item("reconciling", stats.reconciling)?;
        metrics.set_item("quarantined", stats.quarantined)?;
        metrics.set_item("unavailable_bytes", stats.quarantined_bytes)?;
        metrics.set_item("max_admissible_bytes", stats.max_admissible)?;
        metrics.set_item("writes", stats.writes)?;
        metrics.set_item("completed", stats.completed)?;
        metrics.set_item("fenced", stats.fenced)?;
        metrics.set_item("recovered", stats.recovered)?;
        metrics.set_item("sdk_errors", srv.sdk_errors.load(Ordering::Relaxed))?;
        metrics.set_item("sdk_write_ns", srv.sdk_write_ns.load(Ordering::Relaxed))?;
        metrics.set_item(
            "source_verify_ns",
            srv.source_verify_ns.load(Ordering::Relaxed),
        )?;
        metrics.set_item(
            "receive_verify_ns",
            srv.receive_verify_ns.load(Ordering::Relaxed),
        )?;
        metrics.set_item("status_polls", srv.polls.load(Ordering::Relaxed))?;
        metrics.set_item("guards_verified", srv.guarded.load(Ordering::Relaxed))?;
        metrics.set_item("drained", self.host.join(py, Duration::ZERO)?)?;
        Ok(())
    }
}
