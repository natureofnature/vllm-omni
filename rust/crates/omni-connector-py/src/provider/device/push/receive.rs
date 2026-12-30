// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Repeating discovery or checking status is safe. Posting a second
//! pull after a lost response is not. Exposed destinations outlive the
//! caller and remain charged until the SDK owner proves quiescence.

use super::super::ReadOptions;
use super::{host::Service, payload::Memory, Push};
use crate::provider::{permanent, Get};
use omni_connector_runtime::control::transfer::{Completion, Offer, Operation, Request, Status};
use omni_connector_runtime::transport::{monotonic, Error, ReceivePermit};
use pyo3::exceptions::{PyBlockingIOError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict};
use std::io;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

pub(super) struct Read {
    wire: String,
    cancelled: bool,
}

struct OrderedRead<'a> {
    permit: Arc<ReceivePermit>,
    expected: Option<usize>,
    posted: &'a mut bool,
}

struct Caller<'a> {
    endpoint: &'a Push,
    key: &'a str,
    operation: Option<Operation>,
}

impl Drop for Caller<'_> {
    fn drop(&mut self) {
        let mut active = self
            .endpoint
            .active
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(op) = &self.operation {
            self.endpoint.host.service.transfers.abandon(op);
        }
        active.remove(self.key);
    }
}

fn discover(srv: &Service, key: &str, end: Instant) -> io::Result<Option<Offer>> {
    let request = Offer::query(key)?;
    let data = srv.request(
        false,
        &request,
        end.min(Instant::now() + srv.cfg.query),
        &mut false,
    )?;
    Offer::discover(key, srv.cfg.protocol, &data)
}

fn pull(srv: &Service, op: &Operation, end: Instant, sent: &mut bool) -> io::Result<Completion> {
    let mut request = op.request(Request::Pull)?;
    let poll = op.request(Request::Poll)?;
    while srv.transfers.wanted(op) {
        let mut posted = false;
        let reply = srv.request(
            false,
            &request,
            end.min(Instant::now() + srv.cfg.query),
            &mut posted,
        );
        *sent |= posted;
        let status = match reply {
            Ok(frame) => op.status(&frame).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid transfer status binding",
                )
            })?,
            Err(_) if *sent => Status::Pending,
            Err(err) => return Err(err),
        };
        if status != Status::Pending {
            return srv.transfers.settle(op, status).ok_or_else(|| {
                io::Error::other(format!(
                    "native transfer has no publishable result ({status:?})"
                ))
            });
        }
        std::thread::sleep(
            Duration::from_micros(200).min(end.saturating_duration_since(Instant::now())),
        );
        srv.polls.fetch_add(1, Ordering::Relaxed);
        if request != poll {
            request.clone_from(&poll);
        }
    }
    Err(io::Error::new(
        io::ErrorKind::TimedOut,
        "native transfer expired or abandoned",
    ))
}

impl Push {
    pub(super) fn abandon_impl(&self, key: &str) {
        if !self.host.current() {
            return;
        }
        let mut active = self.active.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(read) = active.get_mut(key) {
            read.cancelled = true;
            self.host.service.transfers.cancel(&read.wire);
        }
    }

    fn check_contact(&self, metadata: &Bound<'_, PyDict>) -> PyResult<()> {
        let contact = self
            .host
            .service
            .cfg
            .sender
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("no configured sender"))?;
        for (host, port) in [
            ("source_host", "source_port"),
            ("sender_host", "sender_zmq_port"),
        ] {
            match (metadata.get_item(host)?, metadata.get_item(port)?) {
                (None, None) => {}
                (Some(h), Some(p))
                    if !p.is_instance_of::<PyBool>()
                        && h.extract::<&str>()? == contact.host
                        && p.extract::<u16>()? == contact.port => {}
                _ => {
                    return Err(PyValueError::new_err(
                        "native transfer receipt names an unconfigured peer",
                    ))
                }
            }
        }
        Ok(())
    }

    fn validate(
        &self,
        py: Python<'_>,
        metadata: &Bound<'_, PyDict>,
        offer: &Offer,
    ) -> PyResult<()> {
        let contact = self
            .host
            .service
            .cfg
            .sender
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("no configured sender"))?;
        let receipt = Self::receipt(py, offer, contact)?;
        let has_receipt = [
            "generation",
            "producer_incarnation",
            "native_protocol",
            "sdk_sha256",
            "request_id",
            "data_size",
            "is_fast_path",
        ]
        .iter()
        .try_fold(false, |matched, key| -> PyResult<bool> {
            Ok(matched || metadata.contains(*key)?)
        })?;
        for (name, expected) in receipt.iter() {
            if let Some(value) = metadata.get_item(&name)? {
                if !value.get_type().is(expected.get_type()) || !value.eq(&expected)? {
                    return Err(PyValueError::new_err(
                        "native transfer receipt does not match live generation",
                    ));
                }
            } else if has_receipt {
                return Err(PyValueError::new_err(
                    "native transfer requires a complete receipt",
                ));
            }
        }
        Ok(())
    }

    pub(super) fn get_impl(
        &self,
        py: Python<'_>,
        key: &str,
        wire: &str,
        metadata: Option<&Bound<'_, PyDict>>,
        options: ReadOptions<'_>,
    ) -> PyResult<Get> {
        let managed = options.managed;
        self.receive(py, key, wire, metadata, options, None, |verified, raw| {
            Memory::read(py, verified, raw, managed)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn receive<T>(
        &self,
        py: Python<'_>,
        key: &str,
        wire: &str,
        metadata: Option<&Bound<'_, PyDict>>,
        options: ReadOptions<'_>,
        ordered: Option<OrderedRead<'_>>,
        decode: impl FnOnce(&Bound<'_, PyBytes>, bool) -> PyResult<T>,
    ) -> PyResult<Option<(T, usize)>> {
        self.host.check()?;
        if let Some(input) = metadata {
            self.check_contact(input).map_err(|e| permanent(py, e))?;
        }
        let srv = &self.host.service;
        let start = Instant::now();
        let duration = match options.deadline {
            Some(value) => value.saturating_sub(monotonic()?).min(srv.cfg.timeout),
            None => srv.cfg.timeout,
        };
        if duration.is_zero() {
            return Ok(None);
        }
        let end = start + duration;
        {
            let mut active = self.active.lock().unwrap_or_else(|e| e.into_inner());
            if active.contains_key(key) || active.len() >= srv.cfg.slots {
                return Err(PyBlockingIOError::new_err(
                    "native transfer receive in progress",
                ));
            }
            active.insert(
                key.to_owned(),
                Read {
                    wire: wire.to_owned(),
                    cancelled: false,
                },
            );
        }
        let mut caller = Caller {
            endpoint: self,
            key,
            operation: None,
        };
        let offer = match py.detach(|| discover(srv, wire, end)) {
            Ok(Some(offer)) => offer,
            Ok(None) => return Ok(None),
            Err(e) if e.kind() == io::ErrorKind::TimedOut => return Ok(None),
            Err(e) => return Err(permanent(py, e)),
        };
        if let Some(data) = metadata {
            self.validate(py, data, &offer)
                .map_err(|e| permanent(py, e))?;
        }
        let size = offer.size;
        let raw = offer.raw;
        if let Some(order) = &ordered {
            if !raw
                || size > crate::codec::MAX_FRAME_BYTES
                || order.expected.is_some_and(|n| n != size)
            {
                return Err(PyValueError::new_err(
                    "ordered transfer frame shape mismatch",
                ));
            }
            if order.permit.withdrawn() {
                return Ok(None);
            }
        }
        let lease = match srv.transfers.allocate_destination(size) {
            Ok(v) => v,
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                return Err(PyBlockingIOError::new_err(
                    "native transfer destination capacity in use",
                ))
            }
            Err(e) => return Err(permanent(py, e)),
        };
        let memory = self.host.memory()?;
        memory.guard(py, &lease)?;
        let mut cache_permit = None;
        let op = {
            let active = self.active.lock().unwrap_or_else(|e| e.into_inner());
            if active.get(key).is_none_or(|r| r.cancelled) || Instant::now() >= end {
                return Ok(None);
            }
            // Bind one grant to this exact generation before sending the
            // pull. Revocation also fences a late region callback.
            let permit = match options.lease {
                Some(lease) => {
                    let Some(grant) = lease.grant() else {
                        return Ok(None);
                    };
                    cache_permit = Some(Arc::new(ReceivePermit::cache(grant)));
                    cache_permit.clone()
                }
                None => ordered.as_ref().map(|o| o.permit.clone()),
            };
            srv.transfers
                .receive_if(offer, lease, memory.port, memory.base, end, permit)
        };
        let op = match op {
            Ok(op) => op,
            Err(error) => {
                if let Some(grant) = cache_permit {
                    grant.unposted();
                }
                return Err(error.into());
            }
        };
        caller.operation = Some(op.clone());
        let mut sent = false;
        let pulled = py.detach(|| pull(srv, &op, end, &mut sent));
        if let Some(order) = ordered {
            *order.posted = sent;
        }
        let completed = match pulled {
            Ok(lease) => lease,
            Err(e) if !sent => {
                // The caller must retire the destination first. Once a
                // PULL has left the socket, even a failed reconnect or
                // missing reply must retain the original grant.
                drop(caller);
                if let Some(grant) = cache_permit {
                    grant.unposted();
                }
                if e.kind() == io::ErrorKind::TimedOut {
                    return Ok(None);
                }
                return Err(permanent(py, e));
            }
            Err(e) => return Err(permanent(py, e)),
        };
        let verified = srv
            .verified(py, &memory, &op, completed)
            .map_err(|error| permanent(py, error))?;
        let result = decode(&verified, raw).map_err(|error| permanent(py, error))?;
        let cancelled = self
            .active
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(key)
            .is_none_or(|r| r.cancelled);
        if cancelled
            || options.lease.is_some_and(|l| l.revoked())
            || srv.transfers.stopping()
            || Instant::now() >= end
        {
            return Err(permanent(
                py,
                "consumed transfer expired or abandoned before delivery",
            ));
        }
        Ok(Some((result, size)))
    }
}

impl Push {
    pub fn receive_frame(
        &self,
        py: Python<'_>,
        key: &str,
        expected: Option<usize>,
        deadline: Duration,
        permit: ReceivePermit,
    ) -> Result<Vec<u8>, Error> {
        let mut posted = false;
        let ordered = OrderedRead {
            permit: Arc::new(permit),
            expected,
            posted: &mut posted,
        };
        let result = self.receive(
            py,
            key,
            key,
            None,
            ReadOptions {
                deadline: Some(deadline),
                managed: false,
                lease: None,
            },
            Some(ordered),
            |verified, _| {
                // Already encoded by the emitting worker. Return the checked
                // frame directly to the native decoder.
                let bytes = verified.as_bytes();
                Ok(py.detach(|| bytes.to_vec()))
            },
        );
        match result {
            Ok(Some((bytes, _))) => Ok(bytes),
            Ok(None) if posted => Err(Error::Consumed(io::Error::other(
                "ordered transfer ended after posting",
            ))),
            Ok(None) => Err(Error::Miss),
            Err(e) if posted => Err(Error::Consumed(io::Error::other(e.to_string()))),
            Err(e) if e.is_instance_of::<PyBlockingIOError>(py) => {
                Err(Error::Retryable(io::ErrorKind::WouldBlock.into()))
            }
            Err(e) if e.is_instance_of::<pyo3::exceptions::PyTimeoutError>(py) => {
                Err(Error::Expired)
            }
            Err(e) => Err(Error::Permanent(io::Error::other(e.to_string()))),
        }
    }
}
