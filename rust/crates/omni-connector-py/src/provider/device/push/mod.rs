// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Receiver-initiated pulls over a sender-side WRITE engine. Only the
//! SDK owner dispatches writes. The calling thread handles data staging.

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
        deadline: omni_connector_shm::transfer::Deadline,
        managed: bool,
    ) -> PyResult<crate::provider::Get> {
        self.get_impl(py, key, wire, metadata, deadline, managed)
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

    fn paired_config(&self) -> Option<&Config> {
        Some(&self.host.service.cfg)
    }

    fn put(&self, py: Python<'_>, key: &str, data: &Bound<'_, PyAny>) -> PyResult<Put> {
        self.host.check()?;
        let service = &self.host.service;
        if service.cfg.receiver.is_none() {
            return Err(PyValueError::new_err("no trusted receiver configured"));
        }
        let Some((lease, raw)) = self.host.memory()?.stage(py, &service.transfers, data)? else {
            return Ok((false, 0, None));
        };
        let result =
            service
                .transfers
                .publish(key, raw, lease, Some(Instant::now() + service.cfg.ttl));
        match result {
            Ok(offer) => Ok((
                true,
                offer.size,
                Some(Self::receipt(py, &offer, &service.cfg.bind)?.unbind()),
            )),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Ok((false, 0, None)),
            Err(e) => Err(e.into()),
        }
    }

    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.host.check()?;
        let cfg = &self.host.service.cfg;
        let data = PyDict::new(py);
        data.set_item("host", &cfg.bind.host)?;
        data.set_item("zmq_port", cfg.bind.port)?;
        data.set_item("rpc_port", self.host.memory()?.port)?;
        data.set_item("can_put", cfg.receiver.is_some())?;
        Ok(data)
    }

    fn cleanup(&self, key: &str, prefix: bool) -> PyResult<usize> {
        self.host.check()?;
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
