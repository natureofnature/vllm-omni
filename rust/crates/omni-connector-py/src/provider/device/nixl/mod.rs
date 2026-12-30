// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Direct native NIXL connector. The raw path preserves tensor payloads
//! through NIXL and encodes non-tensor data with the native Omni codec.

mod admission;
mod agent;
mod claims;
mod config;
mod driver;
mod host;
mod ordered;
mod payload;
mod regions;

use super::ordered::Dispatch;
pub(crate) use config::Config;
pub(in crate::provider) use ordered::Frame;

use super::super::{permanent, Get, Put};
use claims::Peer;
use host::Host;
use omni_connector_runtime::control::{address, Book, Channel};
use omni_connector_runtime::kv::lease::ReadLease;
use omni_connector_runtime::transport::{monotonic, ReceivePermit};
use omni_connector_shm::transfer::Deadline;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::net::UdpSocket;
use std::sync::{atomic::Ordering, Arc, Mutex};
use std::time::{Duration, Instant};

fn auto_host() -> String {
    // A UDP connect only asks the kernel to select a local interface.
    // No datagrams or DNS lookups are sent.
    UdpSocket::bind(("0.0.0.0", 0))
        .and_then(|s| {
            s.connect(("192.0.2.1", 9))?;
            s.local_addr()
        })
        .map_or_else(|_| "127.0.0.1".into(), |addr| addr.ip().to_string())
}

pub(crate) struct Nixl {
    host: Host,
    local: Option<(String, u16)>,
    sender: Mutex<Option<(String, u16)>>,
}

enum ReadMode<'a> {
    Direct(Option<&'a Arc<ReadLease>>),
    Ordered(ReceivePermit, &'a mut bool),
}

impl Nixl {
    pub fn open(py: Python<'_>, config: Config) -> PyResult<Arc<Self>> {
        Self::start(py, config, None)
    }

    pub fn start(py: Python<'_>, config: Config, identity: Option<&str>) -> PyResult<Arc<Self>> {
        regions::validate_device(py, &config)?;
        let handshake = identity
            .map(ordered::Handshake::new)
            .transpose()?
            .map(Arc::new);
        let sender = Mutex::new(config.sender.clone());
        let book = Arc::new(Book::new(config.limits()));
        let channel = Channel::default();
        let (local, listener) = if let Some((name, port)) = &config.bind {
            let name = if matches!(name.as_str(), "auto" | "*" | "" | "0.0.0.0" | "::") {
                auto_host()
            } else {
                name.clone()
            };
            let router = book.clone();
            let frame = handshake.clone();
            let listener = py.detach(|| {
                channel.listen(&name, *port, move |bytes| match &frame {
                    Some(version) => version.respond(&router, bytes),
                    None => router.respond(bytes),
                })
            })?;
            (Some((name, listener.port)), Some(listener))
        } else {
            (None, None)
        };
        let host = Host::start(py, config, channel, book, listener, handshake)?;
        Ok(Arc::new(Self {
            host,
            local,
            sender,
        }))
    }

    fn check(&self) -> PyResult<()> {
        if !self.host.current() {
            return Err(PyRuntimeError::new_err(
                "NIXL endpoint cannot be reused after fork",
            ));
        }
        if self.host.lane.closing() {
            return Err(PyRuntimeError::new_err(
                "NIXL endpoint closed or SDK host stopped",
            ));
        }
        Ok(())
    }

    pub fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.check()?;
        let info = PyDict::new(py);
        info.set_item("host", self.local.as_ref().map(|e| &e.0))?;
        info.set_item("zmq_port", self.local.as_ref().map(|e| e.1))?;
        Ok(info)
    }

    pub fn update(&self, name: &str, port: u16) -> PyResult<()> {
        self.check()?;
        if port == 0 {
            return Err(PyValueError::new_err("invalid NIXL sender port"));
        }
        address(name, port)?;
        *self.sender.lock().unwrap_or_else(|e| e.into_inner()) = Some((name.into(), port));
        Ok(())
    }

    pub fn put(&self, py: Python<'_>, key: &str, data: &Bound<'_, PyAny>) -> PyResult<Put> {
        self.check()?;
        let Some(bind) = &self.local else {
            return Err(PyRuntimeError::new_err(
                "a receive-only NIXL endpoint cannot publish",
            ));
        };
        let lane = &self.host.lane;
        if lane.sender_fault.load(Ordering::Acquire) {
            return Err(PyRuntimeError::new_err("NIXL source agent quarantined"));
        }
        let output = regions::outgoing(
            py,
            &lane.cfg,
            &lane.pool,
            &lane.book,
            key,
            regions::Source::Direct(data),
            bind,
        )?;
        let size = output.buffers.size();
        let metadata = lane.publish(py, output)?;
        Ok((true, size, Some(metadata)))
    }

    fn peer(&self, metadata: Option<&Bound<'_, PyDict>>) -> PyResult<Option<Peer>> {
        let mut generation = None;
        let mut endpoint = None;
        if let Some(meta) = metadata {
            if let Some(id) = meta.get_item("generation")? {
                generation = Some(id.extract::<String>()?);
            } else if let Some(schema) = meta.get_item("schema_version")? {
                if schema.eq(1)? {
                    return Ok(None);
                }
                return Err(PyValueError::new_err("unsupported NIXL metadata schema"));
            }
            endpoint = config::endpoint(meta, "sender_host", "sender_zmq_port")?;
            if endpoint.is_none() {
                endpoint = config::endpoint(meta, "source_host", "source_port")?;
            }
        }
        let address = endpoint
            .or_else(|| {
                self.sender
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone()
            })
            .ok_or_else(|| {
                PyValueError::new_err(
                    "NIXL read requires a producer endpoint or unmanaged metadata",
                )
            })?;
        Ok(Some(Peer {
            address,
            generation,
        }))
    }

    pub fn get(
        &self,
        py: Python<'_>,
        key: &str,
        metadata: Option<&Bound<'_, PyDict>>,
        deadline: Deadline,
        lease: Option<&Arc<ReadLease>>,
    ) -> PyResult<Get> {
        self.receive(
            py,
            key,
            metadata,
            deadline,
            ReadMode::Direct(lease),
            |kind, leaves| payload::join(py, kind, leaves),
        )
    }

    fn receive<T>(
        &self,
        py: Python<'_>,
        key: &str,
        metadata: Option<&Bound<'_, PyDict>>,
        deadline: Deadline,
        mode: ReadMode<'_>,
        unpack: impl FnOnce(payload::Format, payload::Leaves) -> PyResult<T>,
    ) -> PyResult<Option<(T, usize)>> {
        self.check()?;
        let lane = &self.host.lane;
        let start = Instant::now();
        let limit = match deadline {
            Some(end) => end.saturating_sub(monotonic()?).min(lane.cfg.transfer),
            None => lane.cfg.transfer,
        };
        if limit.is_zero() {
            return Ok(None);
        }
        let end = start + limit;
        let peer = self.peer(metadata).map_err(|e| permanent(py, e))?;
        let managed = peer.is_some();
        let handshake = match metadata {
            Some(data) => ordered::Handshake::from_metadata(data)?,
            None => lane.claims.handshake.clone(),
        };
        let ordered = handshake.is_some();
        let (permit, consumed, lease) = match mode {
            ReadMode::Direct(lease) => (None, None, lease),
            ReadMode::Ordered(permit, consumed) => (Some(permit), Some(consumed), None),
        };
        let mut claim = lane.claims.open(key, peer, permit, handshake, lease)?;
        if claim.cancelled() {
            return Ok(None);
        }
        let mut bytes = if managed {
            metadata
                .map(|m| m.get_item("size"))
                .transpose()?
                .flatten()
                .map(|v| v.extract::<usize>())
                .transpose()?
        } else {
            None
        };
        if managed && !claim.discover(py, end, &mut bytes)? {
            return Ok(None);
        }
        if !claim.reserve(py, &lane.pool, bytes, end)? {
            return Ok(None);
        }
        let received;
        let details = if managed {
            let fetched = claim.fetch(py, end);
            if let Some(consumed) = consumed {
                *consumed = claim.issued();
            }
            let Some(reply) = fetched.map_err(|e| permanent(py, e))? else {
                return Ok(None);
            };
            received = reply;
            received.bind(py)
        } else {
            lane.unprotected.fetch_add(1, Ordering::Relaxed);
            metadata.expect("unmanaged direct metadata")
        };
        // From this point the claim may be destructive. Never turn a
        // post-claim error into a polling miss or invoke a fallback codec.
        let consume = || -> PyResult<Option<(T, usize)>> {
            if Instant::now() >= end || claim.cancelled() {
                return Err(PyRuntimeError::new_err("NIXL claim expired or abandoned"));
            }
            if ordered
                && (!regions::field(details, "kind")?.eq(payload::Format::Object.name())?
                    || Some(regions::field(details, "size")?.extract::<usize>()?) != bytes)
            {
                return Err(PyValueError::new_err(
                    "ordered NIXL frame does not match discovery",
                ));
            }
            let incoming = regions::incoming(py, &lane.cfg, claim.budget(), details)?;
            let format = incoming.format;
            let (buffers, mut claim) = lane.read(py, incoming, claim, end)?;
            let size = buffers.size();
            let object = unpack(format, buffers.tensors)?;
            if Instant::now() >= end || claim.cancelled() {
                return Err(PyRuntimeError::new_err("NIXL READ expired or abandoned"));
            }
            py.detach(|| claim.ack(Some(end)));
            if Instant::now() >= end || claim.cancelled() {
                return Err(PyRuntimeError::new_err(
                    "NIXL handoff expired or abandoned during ACK",
                ));
            }
            Ok(Some((object, size)))
        };
        consume().map_err(|e| permanent(py, e))
    }

    pub fn abandon(&self, key: &str, lease: Option<&Arc<ReadLease>>) {
        if self.host.current() {
            self.host.lane.claims.abandon(key, lease);
            self.host.lane.wake();
        }
    }

    pub fn cleanup(&self, key: &str, prefix: bool) -> PyResult<usize> {
        self.check()?;
        let lane = &self.host.lane;
        let n = if prefix {
            lane.book.cleanup_prefix(key)
        } else {
            usize::from(lane.book.cleanup(key))
        };
        lane.wake();
        Ok(n)
    }

    pub fn reap(&self) {
        if self.host.current() {
            self.host.lane.wake();
        }
    }

    pub fn health(&self, py: Python<'_>, metrics: &Bound<'_, PyDict>) -> PyResult<()> {
        if !self.host.current() {
            return Err(PyRuntimeError::new_err(
                "NIXL endpoint inherited across fork",
            ));
        }
        let lane = &self.host.lane;
        let held = lane.pool.usage();
        let usage = lane.book.usage();
        let quarantine = lane.quarantined.load(Ordering::Acquire);
        let faulty = lane.failed_reads.load(Ordering::Acquire);
        let (occupied, unanswered, fault_slots) = lane.claims.occupancy();
        let sender_fault = lane.sender_fault.load(Ordering::Acquire);
        let exhausted = held.unavailable_entries >= lane.cfg.max_entries
            || held.unavailable_bytes >= lane.cfg.pool_bytes
            || unanswered + fault_slots >= lane.cfg.read_agents.min(lane.cfg.max_entries);
        if lane.failed.load(Ordering::Acquire) || sender_fault || exhausted {
            metrics.set_item("status", "unhealthy")?;
        } else if quarantine != 0 || faulty != 0 || unanswered != 0 || fault_slots != 0 {
            metrics.set_item("status", "degraded")?;
        }
        metrics.set_item("unavailable_bytes", held.unavailable_bytes)?;
        metrics.set_item("read_agents", lane.read_agents.load(Ordering::Acquire))?;
        metrics.set_item("occupied_read_slots", occupied)?;
        metrics.set_item("unanswered_gets", unanswered)?;
        metrics.set_item("sender_fault", sender_fault)?;
        metrics.set_item("unresolved_read_faults", faulty)?;
        metrics.set_item("pending_requests", usage.publications)?;
        metrics.set_item("claims", usage.claims)?;
        metrics.set_item("claimed_bytes", usage.claimed_bytes)?;
        metrics.set_item("oldest_claim_s", usage.oldest_claim.as_secs_f64())?;
        metrics.set_item("legacy_tombstones", usage.legacy_tombstones)?;
        metrics.set_item("legacy_evictions", usage.legacy_evictions)?;
        metrics.set_item("legacy_refused", usage.legacy_refused)?;
        metrics.set_item("held_bytes", held.bytes)?;
        metrics.set_item("held_entries", held.entries)?;
        metrics.set_item("pending_reads", lane.claims.count())?;
        metrics.set_item("deferred_reads", lane.deferred.load(Ordering::Acquire))?;
        metrics.set_item("quarantined", quarantine)?;
        metrics.set_item(
            "unprotected_reads",
            lane.unprotected.load(Ordering::Relaxed),
        )?;
        metrics.set_item("drained", self.host.join(py, Duration::ZERO)?)?;
        Ok(())
    }

    pub fn stop(&self) {
        if self.host.current() {
            self.host.lane.stop();
        }
    }

    pub fn drain(&self, py: Python<'_>, budget: Duration) -> PyResult<bool> {
        self.host.join(py, budget)
    }
}
