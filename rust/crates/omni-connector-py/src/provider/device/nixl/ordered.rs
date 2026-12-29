// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Ordered byte transport. Each direction has its own agent and resource
//! budget. Direct KV endpoints share the code but never these instances.

use super::super::Reservation;
use super::host::Command;
use super::regions::{self, Outgoing};
use super::{payload, Nixl};
use crate::codec::MAX_FRAME_BYTES;
use omni_connector_runtime::control::{identifier, Book, Charge, Discovery, NOT_FOUND};
use omni_connector_runtime::transport::{monotonic, Error, ReceivePermit, SendPermit};
use pyo3::exceptions::{PyBlockingIOError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::io;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc, Arc, OnceLock,
};
use std::time::{Duration, Instant};

const PROTOCOL: &[u8] = b"omni_nixl_ordered_v1\0";

fn wildcard(host: &str) -> bool {
    host.eq_ignore_ascii_case("auto") || matches!(host, "" | "*" | "0.0.0.0" | "::" | "[::]")
}

impl super::Config {
    pub fn project_ordered(
        &mut self,
        extra: &Bound<'_, PyDict>,
        source: u32,
        sending: bool,
    ) -> PyResult<()> {
        use omni_connector_runtime::kv::Purpose;
        let invalid = || {
            PyValueError::new_err("ordered NIXL requires a valid sender_host and matching nonzero request-forwarding port")
        };
        if std::env::var("VLLM_OMNI_REPLICA_ID").is_ok_and(|id| id.parse::<u32>() != Ok(0)) {
            return Err(PyValueError::new_err(
                "ordered NIXL requires a single worker replica at index 0",
            ));
        }
        if extra.contains("atomic_chunk_shm")?
            || extra.contains("outgoing")?
            || self.memory.as_deref().is_some_and(|v| v != "DRAM")
            || self.device.as_deref().is_some_and(|v| v != "cpu")
        {
            return Err(PyValueError::new_err(
                "ordered NIXL carries DRAM byte frames on one explicit edge",
            ));
        }
        let base = crate::provider::device::route::base(extra)?;
        if base == 0 || !extra.contains("zmq_port")? {
            return Err(invalid());
        }
        let port = Purpose::RequestForwarding
            .port(base, source, 0, 0)
            .map_err(PyValueError::new_err)?;
        let (host, _) = self.bind.take().ok_or_else(invalid)?;
        self.ordered_port = Some(port);
        if host == "auto" && self.sender.is_none() && !extra.contains("sender_host")? {
            self.bind = sending.then_some((host, port));
            return Ok(());
        }
        let contact = match self.sender.take() {
            Some((name, advertised)) if !wildcard(&name) && advertised == port => name,
            None if !extra.contains("sender_host")? && !wildcard(&host) => host.clone(),
            _ => return Err(invalid()),
        };
        let bind = if wildcard(&host) {
            contact.clone()
        } else {
            host
        };
        // The startup receipt carries the address actually bound. Reject
        // a split declaration before opening a listener, even for aliases.
        if bind != contact {
            return Err(invalid());
        }
        self.bind = sending.then_some((bind, port));
        self.sender = Some((contact, port));
        Ok(())
    }

    pub fn check_disjoint(&self, other: &Self) -> PyResult<()> {
        if let (Some(left), Some(right)) = (self.ordered_port, other.ordered_port) {
            if matches!(left.abs_diff(right), 0 | 100) {
                return Err(PyValueError::new_err(
                    "overlapping ordered NIXL forwarding or KV ports",
                ));
            }
        }
        Ok(())
    }
}

pub(super) struct Handshake {
    prefix: Vec<u8>,
    instance: String,
    peer: OnceLock<String>,
    ready: AtomicBool,
}

impl Handshake {
    pub fn from_metadata(data: &Bound<'_, PyDict>) -> PyResult<Option<Arc<Self>>> {
        let identity = data.get_item("ordered_identity")?;
        let epoch = data.get_item("ordered_incarnation")?;
        let (identity, epoch) = match (identity, epoch) {
            (None, None) => return Ok(None),
            (Some(id), Some(boot)) => (id.extract::<String>()?, boot.extract::<String>()?),
            _ => return Err(PyValueError::new_err("incomplete ordered NIXL identity")),
        };
        if identity.len() != 64
            || epoch.len() != 32
            || !identity
                .bytes()
                .chain(epoch.bytes())
                .all(|v| v.is_ascii_hexdigit())
            || data.contains("schema_version")?
            || data.contains("generation")?
            || data.contains("sender_host")?
            || data.contains("sender_zmq_port")?
            || !data.contains("source_host")?
            || !data.contains("source_port")?
        {
            return Err(PyValueError::new_err(
                "invalid ordered NIXL identity or address",
            ));
        }
        Ok(Some(Arc::new(Self {
            prefix: [PROTOCOL, identity.as_bytes()].concat(),
            instance: String::new(),
            peer: OnceLock::from(epoch),
            ready: AtomicBool::new(true),
        })))
    }

    pub fn new(identity: &str) -> io::Result<Self> {
        Ok(Self {
            prefix: [PROTOCOL, identity.as_bytes()].concat(),
            instance: identifier()?,
            peer: OnceLock::new(),
            ready: AtomicBool::new(false),
        })
    }

    pub fn request(&self, key: &str) -> Vec<u8> {
        [self.prefix.as_slice(), key.as_bytes()].concat()
    }

    pub fn respond(&self, book: &Book, request: &[u8]) -> Vec<u8> {
        // Only this discovery protocol grants a generation. Both
        // worker and non-worker consumers use the exact GET/ACK pair.
        if !request.starts_with(PROTOCOL) {
            return match omni_connector_runtime::control::Query::decode(request) {
                Some((query, _)) if query.generation.is_some() => book.respond(request),
                _ => NOT_FOUND.to_vec(),
            };
        }
        let key = request
            .strip_prefix(self.prefix.as_slice())
            .and_then(|k| std::str::from_utf8(k).ok())
            .and_then(|key| Discovery::sized_request(key).ok());
        let Some(query) = key else {
            return NOT_FOUND.to_vec();
        };
        [
            self.prefix.as_slice(),
            self.instance.as_bytes(),
            &book.respond(&query),
        ]
        .concat()
    }

    pub fn decode(&self, answer: &[u8]) -> PyResult<(Discovery, Option<usize>)> {
        let (epoch, raw) = answer
            .strip_prefix(self.prefix.as_slice())
            .and_then(|data| data.split_at_checked(32))
            .ok_or_else(|| PyValueError::new_err("incompatible ordered NIXL peer"))?;
        if !epoch.iter().all(u8::is_ascii_hexdigit) {
            return Err(PyValueError::new_err("invalid ordered NIXL peer identity"));
        }
        let discovery = Discovery::decode_sized(raw)?;
        if self
            .peer
            .get()
            .is_none_or(|expected| expected.as_bytes() != epoch)
        {
            return Err(PyValueError::new_err(
                "ordered NIXL peer restarted or was never authorized",
            ));
        }
        Ok(discovery)
    }
}

pub(in crate::provider) struct Frame {
    // Rust drops fields in declaration order. Release the book before
    // making the pool slot available to another admission.
    pub(super) charge: Charge,
    pub(super) reservation: Reservation,
}

pub(in crate::provider) struct Dispatch {
    pub permit: Arc<SendPermit>,
    pub begin: Box<dyn Fn() -> Result<(), Error> + Sync + Send>,
    pub committed: Box<dyn Fn() + Sync + Send>,
}

pub(super) struct Job {
    pub output: Outgoing,
    pub dispatch: Dispatch,
    pub end: Instant,
    pub answer: mpsc::SyncSender<Result<(), Error>>,
}

fn permanent(reason: impl ToString) -> Error {
    Error::Permanent(io::Error::other(reason.to_string()))
}

impl Nixl {
    pub fn ready(&self) -> bool {
        self.local.is_some()
            || self
                .host
                .lane
                .claims
                .handshake
                .as_ref()
                .is_some_and(|version| version.ready.load(Ordering::Acquire))
    }

    fn preflight(
        &self,
        py: Python<'_>,
        version: &Handshake,
        host: &str,
        port: u16,
    ) -> PyResult<()> {
        let lane = &self.host.lane;
        let probe = version.request("startup");
        let deadline = Instant::now() + lane.cfg.handshake.min(Duration::from_secs(10));
        let answer = py.detach(|| lane.claims.channel.request(host, port, &probe, deadline))?;
        version.decode(&answer)?;
        self.check()
    }

    pub fn verify_source(
        &self,
        py: Python<'_>,
        receipt: &Bound<'_, PyDict>,
        identity: &str,
    ) -> PyResult<()> {
        self.check()?;
        let host = regions::field(receipt, "host")?.extract::<String>()?;
        let port = super::config::port(&regions::field(receipt, "zmq_port")?, false)?;
        let epoch = regions::field(receipt, "incarnation")?.extract::<String>()?;
        if wildcard(&host)
            || epoch.len() != 32
            || identity.len() != 64
            || !epoch
                .bytes()
                .chain(identity.bytes())
                .all(|c| c.is_ascii_hexdigit())
        {
            return Err(PyValueError::new_err("invalid ordered source receipt"));
        }
        let version = Handshake::new(identity)?;
        version.peer.set(epoch).expect("new empty handshake");
        self.preflight(py, &version, &host, port)
    }

    pub fn bound(&self) -> Option<(&str, u16, &str)> {
        let (host, port) = self.local.as_ref()?;
        let version = self.host.lane.claims.handshake.as_ref()?;
        Some((host, *port, version.instance.as_str()))
    }

    pub fn authorize(&self, py: Python<'_>, host: String, port: u16, epoch: &str) -> PyResult<()> {
        self.check()?;
        let lane = &self.host.lane;
        let mismatch =
            || PyValueError::new_err("ordered NIXL peer does not match the worker receipt");
        let version = lane.claims.handshake.as_ref().ok_or_else(mismatch)?;
        if self.local.is_some()
            || wildcard(&host)
            || lane.cfg.ordered_port != Some(port)
            || epoch.len() != 32
            || !epoch.bytes().all(|b| b.is_ascii_hexdigit())
        {
            return Err(mismatch());
        }
        let peer = (host, port);
        let changed =
            |slot: &Option<(String, u16)>| slot.as_ref().is_some_and(|current| current != &peer);
        if changed(&self.sender.lock().unwrap_or_else(|e| e.into_inner()))
            || version.peer.get().is_some_and(|known| known != epoch)
        {
            return Err(mismatch());
        }
        // Fix the expected incarnation before any dial. A conflicting
        // authorization cannot redirect a registered receiver.
        if version.peer.set(epoch.to_owned()).is_err() {
            if !version.ready.load(Ordering::Acquire) {
                return Err(PyValueError::new_err(
                    "ordered NIXL preflight incomplete or failed; a fresh endpoint is required",
                ));
            }
            return if version.peer.get().is_some_and(|known| known == epoch)
                && !changed(&self.sender.lock().unwrap_or_else(|e| e.into_inner()))
            {
                Ok(())
            } else {
                Err(mismatch())
            };
        }
        self.preflight(py, version, &peer.0, port)?;
        let mut slot = self.sender.lock().unwrap_or_else(|e| e.into_inner());
        if changed(&slot) {
            return Err(mismatch());
        }
        *slot = Some(peer);
        version.ready.store(true, Ordering::Release);
        Ok(())
    }

    pub fn reserve_frame(
        &self,
        key: &str,
        size: usize,
        stream: &str,
        generation: u64,
    ) -> Result<Frame, Error> {
        let lane = &self.host.lane;
        if size == 0
            || size > MAX_FRAME_BYTES
            || size > lane.cfg.max_payload
            || size > lane.cfg.pool_bytes
        {
            return Err(permanent(
                "ordered NIXL frame exceeds the configured bounds",
            ));
        }
        if lane.closing() || lane.sender_fault.load(Ordering::Acquire) {
            return Err(permanent("NIXL sender unavailable"));
        }
        // Check a duplicate publication before transient pool pressure
        // can hide it. Both reservations must succeed before queueing.
        let charge = lane
            .book
            .reserve_for(key, size, Some((stream.to_owned(), generation)))
            .map_err(|error| match error.kind() {
                io::ErrorKind::WouldBlock => Error::Retryable(error),
                _ => Error::Permanent(error),
            })?;
        let reservation = lane
            .pool
            .try_reserve(size)
            .ok_or_else(|| Error::Retryable(io::ErrorKind::WouldBlock.into()))?;
        Ok(Frame {
            reservation,
            charge,
        })
    }

    pub fn send_frame(
        &self,
        py: Python<'_>,
        key: &str,
        raw: &[u8],
        frame: Frame,
        deadline: Duration,
        dispatch: Dispatch,
    ) -> Result<Vec<u8>, Error> {
        let lane = &self.host.lane;
        let start = Instant::now();
        let remaining = deadline.saturating_sub(monotonic()?).min(lane.cfg.transfer);
        if remaining.is_zero() {
            return Err(Error::Expired);
        }
        let end = start + remaining;
        let local = self
            .local
            .as_ref()
            .ok_or_else(|| permanent("NIXL sender has no listener"))?;
        let output = regions::outgoing(
            py,
            &lane.cfg,
            &lane.pool,
            &lane.book,
            key,
            regions::Source::Frame(raw, frame),
            local,
        )
        .map_err(permanent)?;
        let (answer, wait) = mpsc::sync_channel(1);
        lane.submit(Command::Ordered(Box::new(Job {
            output,
            end,
            dispatch,
            answer,
        })))
        .map_err(permanent)?;
        // Runtime owns the logical deadline. Keep occupying the host
        // slot until the driver really returns or drops the command.
        py.detach(move || wait.recv())
            .map_err(|_| Error::Unknown(io::Error::other("NIXL publication driver stopped")))??;
        Ok(Vec::new())
    }

    pub fn receive_frame(
        &self,
        py: Python<'_>,
        key: &str,
        size: Option<usize>,
        deadline: Duration,
        permit: ReceivePermit,
    ) -> Result<Vec<u8>, Error> {
        let mut consumed = false;
        let result = self.receive(
            py,
            key,
            None,
            Some(deadline),
            Some((permit, &mut consumed)),
            |kind, mut leaves| {
                if kind != payload::Format::Object || leaves.len() != 1 {
                    return Err(PyValueError::new_err("invalid ordered NIXL frame"));
                }
                let value = payload::header_bytes(py, leaves.remove(0))?;
                let bytes = value.as_bytes();
                if bytes.is_empty()
                    || bytes.len() > MAX_FRAME_BYTES
                    || size.is_some_and(|n| n != bytes.len())
                {
                    return Err(PyValueError::new_err("invalid ordered NIXL frame size"));
                }
                Ok(py.detach(|| bytes.to_vec()))
            },
        );
        match result {
            Ok(Some((bytes, _))) => Ok(bytes),
            Ok(None) => Err(Error::Miss),
            Err(e) if consumed => Err(Error::Consumed(io::Error::other(e.to_string()))),
            Err(e) if e.is_instance_of::<PyBlockingIOError>(py) => {
                Err(Error::Retryable(io::ErrorKind::WouldBlock.into()))
            }
            Err(e) => Err(permanent(e)),
        }
    }

    pub fn retire_stream(&self, stream: &str, generation: u64) -> usize {
        let lane = &self.host.lane;
        let retired = lane.book.cleanup_generation(stream, generation);
        lane.wake();
        retired
    }

    pub fn unavailable(&self) -> bool {
        let lane = &self.host.lane;
        lane.closing()
            || lane.failed.load(Ordering::Acquire)
            || lane.sender_fault.load(Ordering::Acquire)
    }
}
