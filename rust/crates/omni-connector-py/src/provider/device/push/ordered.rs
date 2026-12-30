// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! One registered process owner serves zero or one edge in either
//! direction. Each edge gets its own quota and explicit peer right.

use super::{host::Host, Config, Push};
use omni_connector_runtime::control::transfer::{Realm, Rights};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

pub(super) struct Ordered {
    pub rights: Rights,
    pub incoming_quota: Option<(usize, usize)>,
}

#[derive(Default)]
pub(in crate::provider) struct Projection {
    rights: Rights,
    input: Option<Config>,
    output: Option<Config>,
}

pub(in crate::provider) struct Plan {
    settings: Mutex<Option<(Config, Ordered)>>,
    owner: OnceLock<Arc<Push>>,
}

impl Projection {
    pub fn add(
        &mut self,
        cfg: &Config,
        sending: bool,
        edge: (u32, u32),
        identity: &str,
    ) -> PyResult<()> {
        let receiver = cfg
            .receiver
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("paired transfer missing callback"))?;
        let contact = if sending { receiver } else { &cfg.bind };
        let role = Realm::new(
            identity,
            edge.0,
            edge.1,
            sending,
            &contact.host,
            contact.port,
        )?;
        if sending {
            self.output = Some(cfg.clone());
            self.rights.outbound = Some(role);
        } else {
            let mut local = cfg.clone();
            local.sender = Some(cfg.bind.clone());
            local.bind = receiver.clone();
            local.receiver = None;
            self.input = Some(local);
            self.rights.inbound = Some(role);
        }
        Ok(())
    }

    pub fn finish(self) -> PyResult<Option<Arc<Plan>>> {
        let (cfg, incoming_quota) = match (self.input, self.output) {
            (None, None) => return Ok(None),
            (Some(cfg), None) | (None, Some(cfg)) => (cfg, None),
            (Some(input), Some(mut output)) => {
                if input.bind != output.bind
                    || input.protocol != output.protocol
                    || input.query != output.query
                    || input.timeout != output.timeout
                    || input.sender == output.receiver
                {
                    return Err(PyValueError::new_err("ordered transfer middle stage requires one contact, distinct peers and matching protocol and timeouts"));
                }
                output.sender = input.sender;
                output.size = output
                    .size
                    .checked_add(input.size)
                    .filter(|size| *size <= isize::MAX as usize - 4096)
                    .ok_or_else(|| {
                        PyValueError::new_err("ordered registered pool size overflow")
                    })?;
                output.slots += input.slots;
                (output, Some((input.size, input.slots)))
            }
        };
        let ordered = Ordered {
            rights: self.rights,
            incoming_quota,
        };
        Ok(Some(Arc::new(Plan {
            settings: Mutex::new(Some((cfg, ordered))),
            owner: OnceLock::new(),
        })))
    }
}

impl Plan {
    /// Ordered SDK lanes start serially after the weak shutdown handle
    /// exists. The second lane can only reuse the completed first owner.
    pub fn open(&self, py: Python<'_>) -> PyResult<Arc<Push>> {
        if let Some(owner) = self.owner.get() {
            return Ok(owner.clone());
        }
        let (cfg, ordered) = self
            .settings
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .ok_or_else(|| {
                PyRuntimeError::new_err("paired SDK startup already in progress or failed")
            })?;
        let owner = Arc::new(Push {
            host: Host::start(py, cfg, Some(ordered))?,
            active: Mutex::default(),
        });
        self.owner
            .set(owner.clone())
            .map_err(|_| PyRuntimeError::new_err("duplicate paired owner"))?;
        Ok(owner)
    }
}

impl Push {
    pub fn unavailable(&self) -> bool {
        self.host.check().is_err()
    }
    pub fn ready(&self, sending: bool) -> bool {
        self.host
            .service
            .rights
            .as_ref()
            .and_then(|r| r.direction(sending))
            .is_some_and(Realm::ready)
    }

    pub fn bound(&self) -> (&str, u16, &str) {
        let srv = &self.host.service;
        (
            &srv.cfg.bind.host,
            srv.cfg.bind.port,
            srv.transfers.incarnation(),
        )
    }

    pub fn authorize(
        &self,
        py: Python<'_>,
        sending: bool,
        host: &str,
        port: u16,
        epoch: &str,
    ) -> PyResult<()> {
        self.host.check()?;
        let srv = &self.host.service;
        let link = srv
            .rights
            .as_ref()
            .and_then(|v| v.direction(sending))
            .ok_or_else(|| PyValueError::new_err("unexpected paired direction"))?;
        let deadline = Instant::now() + Duration::from_secs(5);
        py.detach(|| {
            link.authorize(
                &srv.channel,
                srv.transfers.incarnation(),
                (host, port),
                epoch,
                deadline,
            )
        })?;
        self.host.check()
    }
}

use super::super::ordered::Dispatch;
use omni_connector_runtime::control::transfer::Publication;
use omni_connector_runtime::transport::{monotonic, Error};
use std::io;

fn permanent(e: impl ToString) -> Error {
    Error::Permanent(io::Error::other(e.to_string()))
}

impl Push {
    pub fn reserve_frame(
        &self,
        key: &str,
        size: usize,
        stream: &str,
        generation: u64,
    ) -> Result<Publication, Error> {
        let srv = &self.host.service;
        if size > crate::codec::MAX_FRAME_BYTES
            || !srv
                .rights
                .as_ref()
                .and_then(|v| v.outbound.as_ref())
                .is_some_and(|v| v.ready() && v.owns(key))
        {
            return Err(permanent(
                "invalid or unauthorized ordered transfer publication",
            ));
        }
        srv.transfers
            .reserve_frame(key, size, stream, generation)
            .map_err(|err| match err.kind() {
                io::ErrorKind::WouldBlock => Error::Retryable(err),
                _ => Error::Permanent(err),
            })
    }

    pub fn send_frame(
        &self,
        py: Python<'_>,
        bytes: &[u8],
        mut frame: Publication,
        deadline: Duration,
        dispatch: Dispatch,
    ) -> Result<Vec<u8>, Error> {
        if deadline <= monotonic()? {
            return Err(Error::Expired);
        }
        self.host
            .memory()
            .and_then(|m| m.stage_frame(py, bytes, frame.lease()))
            .map_err(permanent)?;
        // No SDK write has begun. This grant makes a private staged
        // source discoverable. A peer's later pull has its own grant.
        py.detach(|| {
            (dispatch.begin)()?;
            frame
                .publish_if(|| dispatch.permit.publishable())
                .map_err(|err| {
                    if err.kind() == io::ErrorKind::Interrupted {
                        Error::Expired
                    } else {
                        Error::Permanent(err)
                    }
                })?;
            (dispatch.committed)();
            Ok(Vec::new())
        })
    }

    pub fn retire_stream(&self, stream: &str, generation: u64) -> usize {
        self.host
            .service
            .transfers
            .cleanup_generation(stream, generation)
    }
}
