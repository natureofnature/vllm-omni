// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! One SDK owner, credential, arena and control authority per ordered
//! direction. Both ends open locally before the receiver proves its epoch.

use super::super::ordered::Dispatch;
use super::{buffer, Config, Failure, Host, Read, ReadEndpoint};
use omni_connector_runtime::control::read::{Credential, Reservation};
use omni_connector_runtime::transport::{monotonic, Error, ReceivePermit};
use pyo3::{
    exceptions::{PyBlockingIOError, PyValueError},
    prelude::*,
    types::PyBytes,
};
use std::io;
use std::sync::{atomic::Ordering::Acquire, Arc};
use std::time::{Duration, Instant};

fn permanent(error: impl ToString) -> Error {
    Error::Permanent(io::Error::other(error.to_string()))
}

impl ReadEndpoint {
    pub fn open_ordered(
        py: Python<'_>,
        cfg: Config,
        credential: Credential,
    ) -> PyResult<Arc<Self>> {
        Ok(Arc::new(Self {
            host: Host::start(py, cfg, Some(credential))?,
        }))
    }

    pub fn unavailable(&self) -> bool {
        let srv = &self.host.service;
        !self.host.current()
            || srv.stopping.load(Acquire)
            || srv.failed.load(Acquire)
            || srv.lost_release.load(Acquire) != 0
    }

    pub fn ready(&self) -> bool {
        let srv = &self.host.service;
        !self.unavailable()
            && (srv.cfg.xgmi_hip.is_none() || crate::xgmi::live())
            && (srv.sources.get().is_some_and(|s| s.authorized())
                || srv.peer.get().is_some_and(|p| p.authorized()))
    }

    pub fn bound(&self) -> Option<(&str, u16, &str)> {
        let srv = &self.host.service;
        srv.sources
            .get()
            .map(|_| (srv.cfg.host.as_str(), srv.cfg.port, srv.epoch.as_str()))
    }

    pub fn retained(&self) -> bool {
        let cfg = &self.host.service.cfg;
        cfg.sender && cfg.xgmi_hip.is_some() && crate::xgmi::exposed()
    }

    pub fn authorize(&self, py: Python<'_>, host: &str, port: u16, epoch: &str) -> PyResult<()> {
        self.host.check()?;
        let srv = &self.host.service;
        let peer = srv
            .peer
            .get()
            .filter(|_| host == srv.cfg.origin && port == srv.cfg.port)
            .ok_or_else(|| PyValueError::new_err("unexpected ordered READ source"))?;
        py.detach(|| peer.authorize(epoch, Instant::now() + Duration::from_secs(5)))?;
        self.host.check()
    }

    pub fn reserve_frame(
        &self,
        key: &str,
        size: usize,
        stream: &str,
        generation: u64,
    ) -> Result<Reservation, Error> {
        let srv = &self.host.service;
        let suffix = format!("@{}_{}", srv.cfg.source, srv.cfg.target);
        let source = srv
            .sources
            .get()
            .filter(|_| {
                self.ready() && key.ends_with(&suffix) && size <= crate::codec::MAX_FRAME_BYTES
            })
            .ok_or_else(|| permanent("invalid or unauthorized ordered READ publication"))?;
        source
            .reserve(key, size, Some((stream, generation)))
            .map_err(|error| {
                if error.kind() == io::ErrorKind::WouldBlock {
                    Error::Retryable(error)
                } else {
                    Error::Permanent(error)
                }
            })
    }

    pub fn send_frame(
        &self,
        py: Python<'_>,
        bytes: &[u8],
        reservation: Reservation,
        deadline: Duration,
        dispatch: Dispatch,
    ) -> Result<Vec<u8>, Error> {
        if deadline <= monotonic()? {
            return Err(Error::Expired);
        }
        let tensor = py
            .import("torch")
            .and_then(|torch| buffer::from_bytes(py, &torch, bytes))
            .map_err(permanent)?;
        let digest = self.stage(py, &reservation, tensor).map_err(permanent)?;
        py.detach(|| {
            (dispatch.begin)()?;
            // A private staged frame becomes visible once. Ordered
            // sources retire only on withdrawal, shutdown or RELEASE.
            reservation
                .publish(false, digest, None, || {
                    (self.host.service.cfg.xgmi_hip.is_none() || crate::xgmi::live())
                        && dispatch.permit.publishable()
                })
                .map_err(|error| {
                    if error.kind() == io::ErrorKind::Interrupted {
                        Error::Expired
                    } else {
                        Error::Permanent(error)
                    }
                })?;
            (dispatch.committed)();
            Ok(Vec::new())
        })
    }

    pub fn retire_stream(&self, stream: &str, generation: u64) -> usize {
        self.host
            .service
            .sources
            .get()
            .map_or(0, |source| source.retire_stream(stream, generation))
    }

    pub fn receive_frame(
        &self,
        py: Python<'_>,
        key: &str,
        expected: Option<usize>,
        deadline: Duration,
        permit: ReceivePermit,
    ) -> Result<Vec<u8>, Error> {
        if !self.ready() {
            return Err(permanent("ordered READ peer not authorized"));
        }
        let cfg = self.check(key).map_err(permanent)?;
        let wait = deadline.saturating_sub(monotonic()?).min(cfg.timeout);
        if wait.is_zero() || permit.withdrawn() {
            return Err(Error::Expired);
        }
        let read = Read::new(
            key,
            key,
            Instant::now() + wait,
            None,
            false,
            super::request::Access::Ordered {
                permit,
                expected,
                deadline,
            },
        );
        let caller = self.host.service.enqueue(read).map_err(|error| {
            if error.is_instance_of::<PyBlockingIOError>(py) {
                Error::Retryable(io::ErrorKind::WouldBlock.into())
            } else {
                permanent(error)
            }
        })?;
        let op = &caller.op;
        match py.detach(|| op.wait()) {
            Ok(Some(output)) if op.active() => {
                // The SDK owner already verified and copied the frame.
                // Only the native worker decoder interprets this payload.
                let bytes = output
                    .value
                    .bind(py)
                    .cast::<PyBytes>()
                    .map_err(|_| Error::Consumed(io::Error::other("invalid ordered READ buffer")))?
                    .as_bytes();
                Ok(py.detach(|| bytes.to_vec()))
            }
            Err(Failure::Busy) => Err(Error::Retryable(io::ErrorKind::WouldBlock.into())),
            Err(Failure::Terminal(error)) if op.claimed() => {
                Err(Error::Consumed(io::Error::other(error)))
            }
            Ok(_) if op.claimed() => Err(Error::Consumed(io::Error::other(
                "ordered READ expired after claim",
            ))),
            _ if op.revoked() || deadline <= monotonic()? => Err(Error::Expired),
            Err(Failure::Terminal(error)) => Err(permanent(error)),
            // A local queue or attempt timeout did not consume this
            // request. Keep the original credit and its original clock.
            Ok(_) => Err(Error::Miss),
        }
    }
}
