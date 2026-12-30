// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Experimental receiver-issued accelerator READs. Both SDKs use the
//! same claim protocol. Direct calls never invoke Python connector code.
mod config;
mod host;
mod memory;
mod ordered;
mod profile;
mod release;
mod request;
mod sdk;
mod xgmi;
pub(crate) use config::Config;

use super::buffer;
use crate::{
    codec,
    provider::{permanent, Get, Put},
};
use host::Host;
use omni_connector_runtime::{control::read::Offer, transport::monotonic};
use pyo3::{
    exceptions::{PyBlockingIOError, PyRuntimeError, PyValueError},
    prelude::*,
    types::{PyBytes, PyDict},
};
use request::{Failure, Read};
use std::{
    io,
    sync::{
        atomic::Ordering::{Acquire, Relaxed},
        Arc, Weak,
    },
    time::{Duration, Instant},
};

pub(crate) struct ReadEndpoint {
    host: Host,
}

impl ReadEndpoint {
    pub fn open(py: Python<'_>, cfg: Config) -> PyResult<Arc<Self>> {
        Ok(Arc::new(Self {
            host: Host::start(py, cfg, None)?,
        }))
    }
    fn check(&self, wire: &str) -> PyResult<&Config> {
        self.host.check()?;
        let cfg = &self.host.service.cfg;
        let suffix = format!("@{}_{}", cfg.source, cfg.target);
        if !wire
            .strip_suffix(&suffix)
            .is_some_and(|key| !key.is_empty())
        {
            return Err(PyValueError::new_err(
                "READ key does not belong to this edge",
            ));
        }
        Ok(cfg)
    }

    fn stage(
        &self,
        py: Python<'_>,
        reserved: &omni_connector_runtime::control::read::Reservation,
        bytes: Bound<'_, PyAny>,
    ) -> PyResult<[u8; 32]> {
        let srv = &self.host.service;
        let memory = srv
            .memory
            .get()
            .and_then(Weak::upgrade)
            .ok_or_else(|| PyRuntimeError::new_err("READ registration retired"))?;

        match memory.stage(py, reserved.lease(), &bytes) {
            Ok(v) => Ok(v),
            Err(error) => {
                // Staging may have enqueued device work before raising.
                if memory.sync(py).is_err() {
                    std::mem::forget(bytes.unbind());
                }
                srv.poison();
                Err(error)
            }
        }
    }

    fn receipt<'py>(&self, py: Python<'py>, offer: &Offer) -> PyResult<Bound<'py, PyDict>> {
        let cfg = &self.host.service.cfg;
        let data = PyDict::new(py);
        data.set_item("request_id", &offer.key)?;
        data.set_item("source_host", &cfg.origin)?;
        data.set_item("source_port", cfg.port)?;
        data.set_item("producer_incarnation", &offer.producer)?;
        data.set_item("generation", &offer.generation)?;
        data.set_item("data_size", offer.size)?;
        data.set_item("is_fast_path", offer.raw)?;
        data.set_item(
            "payload_digest",
            PyBytes::new(py, &offer.digest).call_method0("hex")?,
        )?;
        data.set_item("sdk_sha256", &cfg.binary)?;
        data.set_item("native_protocol", "omni.read.v1")?;
        Ok(data)
    }

    fn parse_receipt(
        &self,
        py: Python<'_>,
        wire: &str,
        data: &Bound<'_, PyDict>,
    ) -> PyResult<Offer> {
        let invalid = || PyValueError::new_err("invalid or conflicting READ receipt");
        let item = |key: &str| data.get_item(key)?.ok_or_else(invalid);
        let digest = item("payload_digest")?.extract::<String>()?;
        if digest.len() != 64 {
            return Err(invalid());
        }
        let raw = py
            .get_type::<PyBytes>()
            .call_method1("fromhex", (digest,))?;
        let offer = Offer {
            key: wire.to_owned(),
            producer: item("producer_incarnation")?.extract()?,
            generation: item("generation")?.extract()?,
            size: item("data_size")?.extract()?,
            raw: item("is_fast_path")?.extract()?,
            digest: raw
                .cast::<PyBytes>()?
                .as_bytes()
                .try_into()
                .map_err(|_| invalid())?,
        };
        let expected = self.receipt(py, &offer)?;
        if data.len() != expected.len() {
            return Err(invalid());
        }
        for (name, v) in expected.iter() {
            let actual = data.get_item(&name)?.ok_or_else(invalid)?;
            if !actual.get_type().is(v.get_type()) || !actual.eq(&v)? {
                return Err(invalid());
            }
        }
        Ok(offer)
    }
}
impl super::Registered for ReadEndpoint {
    fn read_config(&self) -> Option<&Config> {
        Some(&self.host.service.cfg)
    }
    fn sender(&self) -> Option<(String, u16)> {
        let cfg = &self.host.service.cfg;
        Some((cfg.origin.clone(), cfg.port))
    }

    fn put(&self, py: Python<'_>, wire: &str, data: &Bound<'_, PyAny>) -> PyResult<Put> {
        let cfg = self.check(wire)?;
        let srv = &self.host.service;
        let sources = srv
            .sources
            .get()
            .ok_or_else(|| PyValueError::new_err("a READ receiver cannot publish"))?;
        let Some((value, size, raw)) = buffer::source(py, data)? else {
            return Ok((false, 0, None));
        };
        let reserved = match sources.reserve(wire, size, None) {
            Ok(v) => v,
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::InvalidInput
                        | io::ErrorKind::AlreadyExists
                        | io::ErrorKind::WouldBlock
                ) =>
            {
                return Ok((false, 0, None))
            }
            Err(error) => return Err(error.into()),
        };
        let bytes = buffer::view(py, &value, size)?;
        let digest = self.stage(py, &reserved, bytes)?;
        let published = reserved.publish(raw, digest, Some(Instant::now() + cfg.ttl), || {
            !srv.stopping.load(Acquire)
        })?;
        Ok((true, size, Some(self.receipt(py, &published)?.unbind())))
    }

    fn get(
        &self,
        py: Python<'_>,
        key: &str,
        wire: &str,
        metadata: Option<&Bound<'_, PyDict>>,
        options: super::ReadOptions<'_>,
    ) -> PyResult<Get> {
        let cfg = self.check(wire)?;
        let start = Instant::now();
        let wait = match options.deadline {
            Some(d) => d.saturating_sub(monotonic()?).min(cfg.timeout),
            None => cfg.timeout,
        };
        if wait.is_zero() {
            return Ok(None);
        }
        let receipt = metadata
            .map(|data| self.parse_receipt(py, wire, data))
            .transpose()
            .map_err(|e| permanent(py, e))?;
        let caller = self.host.service.enqueue(Read::new(
            key,
            wire,
            start + wait,
            receipt,
            options.managed,
            request::Access::Direct(options.lease.cloned()),
        ))?;
        let reply = py.detach(|| caller.op.wait());
        let output = match reply {
            Ok(Some(value)) => value,
            Ok(None) => return Ok(None),
            Err(Failure::Busy) => {
                return Err(PyBlockingIOError::new_err("native READ destination busy"))
            }
            Err(Failure::Terminal(reason)) => return Err(permanent(py, reason)),
        };
        let object = if output.raw {
            output.value
        } else {
            let bytes = output.value.bind(py).cast::<PyBytes>()?;
            codec::decode(py, bytes.as_bytes()).map_err(|err| permanent(py, err))?
        };
        if !caller.op.active() {
            return Err(permanent(py, "completed READ expired or abandoned"));
        }
        Ok(Some((object, output.size)))
    }

    fn abandon(&self, key: &str) {
        if self.host.current() {
            self.host.service.abandon(key)
        }
    }
    fn stop(&self) {
        self.host.stop()
    }
    fn drain(&self, py: Python<'_>, budget: Duration) -> PyResult<bool> {
        self.host.drain(py, budget)
    }
    fn cleanup(&self, key: &str, prefix: bool) -> PyResult<usize> {
        self.host.check()?;
        Ok(self
            .host
            .service
            .sources
            .get()
            .map_or(0, |s| s.cleanup(key, prefix)))
    }
    fn reap(&self) {
        if self.host.current() {
            if let Some(source) = self.host.service.sources.get() {
                source.reap(Instant::now());
            }
        }
    }
    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.host.check()?;
        let cfg = &self.host.service.cfg;
        let info = PyDict::new(py);
        info.set_item("host", &cfg.host)?;
        info.set_item("can_put", cfg.sender)?;
        if cfg.sender {
            info.set_item("zmq_port", cfg.port)?
        }
        Ok(info)
    }

    fn health(&self, py: Python<'_>, metrics: &Bound<'_, PyDict>) -> PyResult<()> {
        if !self.host.current() {
            return Err(PyRuntimeError::new_err(
                "READ endpoint inherited across fork",
            ));
        }
        let srv = &self.host.service;
        let usage = srv.pool.usage();
        let activity = srv.sources.get().map(|s| s.stats()).unwrap_or_default();
        if srv.failed.load(Acquire) || srv.lost_release.load(Relaxed) > 0 {
            metrics.set_item("status", "unhealthy")?
        }
        metrics.set_item("native_protocol", "omni.read.v1")?;
        metrics.set_item("experimental", true)?;
        metrics.set_item("sdk_sha256", &srv.cfg.binary)?;
        metrics.set_item("pending_reads", srv.pending())?;
        metrics.set_item("held_entries", usage.buffers)?;
        metrics.set_item("held_bytes", usage.reserved)?;
        metrics.set_item("pending_requests", activity.ready)?;
        metrics.set_item("live_claims", activity.claimed)?;
        metrics.set_item("grants", activity.granted)?;
        metrics.set_item("released", activity.released)?;

        metrics.set_item("sdk_reads", srv.reads.load(Relaxed))?;
        metrics.set_item("guards_verified", srv.verified.load(Relaxed))?;
        metrics.set_item("pending_releases", srv.pending_releases.load(Relaxed))?;
        metrics.set_item("release_errors", srv.lost_release.load(Relaxed))?;
        let retained = self.retained();
        if let Some(hash) = &srv.cfg.xgmi_hip {
            metrics.set_item("sdk_hip_sha256", hash)?;
            metrics.set_item("retained_until_exit", retained)?;
            metrics.set_item("retained_bytes", if retained { srv.cfg.size } else { 0 })?;
        }
        metrics.set_item("drained", !retained && self.drain(py, Duration::ZERO)?)?;
        Ok(())
    }
}
