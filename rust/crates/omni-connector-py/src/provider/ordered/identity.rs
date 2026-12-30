// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Startup attestation from the same effective settings used by each SDK.
//! No endpoint, interpreter import or network operation is needed.

use super::{resolve_native_spec, Config, Kind, Spec};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use serde::Serialize;
use sha2::{Digest, Sha256};

pub(super) struct Identity {
    pub shared: String,
    pub local: String,
    pub credentials: bool,
}

// Credential values affect whether two declarations can safely collapse
// to a single spec. Compare them only in memory, never in a fingerprint.
const CREDENTIALS: &[&str] = &[
    "credentials",
    "password",
    "token",
    "access_token",
    "api_key",
    "access_key",
    "secret",
    "secret_key",
    "access_key_id",
    "secret_access_key",
    "client_secret",
    "private_key",
    "auth",
    "authorization",
];

fn has_credentials(extra: &Bound<'_, PyDict>) -> PyResult<bool> {
    for key in CREDENTIALS {
        if extra.get_item(key)?.is_some_and(|value| !value.is_none()) {
            return Ok(true);
        }
    }
    Ok(false)
}

fn same_credentials(left: &Bound<'_, PyDict>, right: &Bound<'_, PyDict>) -> PyResult<bool> {
    for key in CREDENTIALS {
        let a = left.get_item(key)?.filter(|value| !value.is_none());
        let b = right.get_item(key)?.filter(|value| !value.is_none());
        match (a, b) {
            (None, None) => {}
            (Some(a), Some(b)) if a.get_type().is(b.get_type()) && a.eq(&b)? => {}
            _ => return Ok(false),
        }
    }
    Ok(true)
}

// These fields are compared after parsing defaults and numeric spellings.
// Every other declared policy/transport option must agree if present on
// both sides. One-sided options survive the merge in either stage order.
fn normalized(kind: &Kind, key: &str) -> bool {
    if matches!(
        key,
        "stage_id"
            | "role"
            | "from_stage"
            | "to_stage"
            | "implementation"
            | "atomic_chunk_shm"
            | "wakeup_scope"
    ) {
        return true;
    }
    match kind {
        Kind::Shm => false,
        #[cfg(feature = "control-zmq")]
        Kind::Read(_) => matches!(
            key,
            "zmq_port"
                | "memory_pool_size"
                | "max_pending_transfers"
                | "transfer_timeout_ms"
                | "control_timeout_ms"
                | "shutdown_grace_ms"
        ),
        #[cfg(feature = "control-zmq")]
        Kind::Push(_) => matches!(
            key,
            "zmq_port"
                | "receiver_zmq_port"
                | "memory_pool_size"
                | "max_pending_transfers"
                | "transfer_timeout_ms"
                | "control_timeout_ms"
                | "buffer_ttl_seconds"
        ),
        #[cfg(feature = "control-zmq")]
        Kind::Nixl(cfg) => key == "zmq_port" || (key == "sender_zmq_port" && cfg.sender.is_some()),
        Kind::Store(Config::Mooncake { .. }) => matches!(
            key,
            "host" | "master" | "metadata_server" | "segment" | "localbuf" | "proto" | "rdma"
        ),
        Kind::Store(Config::Yuanrong { .. }) => matches!(
            key,
            "host" | "port" | "get_sub_timeout_ms" | "request_timeout_ms"
        ),
    }
}

pub(super) fn claim(
    source: u32,
    target: u32,
    name: &str,
    extra: &Bound<'_, PyDict>,
    sending: bool,
) -> PyResult<Spec> {
    let cache = name == "MooncakeTransferEngineConnector" && extra.contains("paired_kv_layout")?;
    // Cache declarations are compared before deployment scope injection.
    // This temporary value is never returned, bound or used for I/O.
    let comparison;
    let options = if cache {
        comparison = extra.copy()?;
        comparison.set_item("wakeup_scope", "declaration")?;
        &comparison
    } else {
        extra
    };
    #[cfg(feature = "control-zmq")]
    if crate::provider::is_device_read(name) {
        return crate::provider::spec::ordered_read(source, target, name, extra, sending);
    }
    #[cfg(feature = "control-zmq")]
    let normalized;
    #[cfg(feature = "control-zmq")]
    let options = if name == "NixlConnector" && extra.contains("zmq_port")? {
        normalized = extra.copy()?;
        normalized.set_item("zmq_port", crate::provider::device::route::base(extra)?)?;
        &normalized
    } else {
        options
    };
    let config = resolve_native_spec(
        name,
        options,
        Some(if sending { source } else { target }),
        Some(if sending { "sender" } else { "receiver" }),
        Some(source),
        Some(target),
        (name == "MooncakeTransferEngineConnector").then_some(if cache {
            "kv_transfer"
        } else {
            "request_forwarding"
        }),
        0,
        0,
        false,
    )?;
    let mut spec = Spec::parse(name, &config)?;
    if cache {
        spec.scope = extra
            .get_item("wakeup_scope")?
            .filter(|v| !v.is_none())
            .map(|v| v.extract())
            .transpose()?;
    }
    // An edge declaration describes the sender base and the receiver's
    // callback. Validate each side as actually deployed, then compare in
    // the same orientation before collapsing duplicate declarations.
    #[cfg(feature = "control-zmq")]
    if let Kind::Push(endpoint) = &mut spec.kind {
        if !sending {
            let sender = endpoint
                .sender
                .take()
                .ok_or_else(|| PyValueError::new_err("missing paired source"))?;
            endpoint.receiver = Some(std::mem::replace(&mut endpoint.bind, sender));
        }
    }
    if matches!(spec.kind, Kind::Store(_)) && extra.contains("atomic_chunk_shm")? {
        return Err(PyValueError::new_err("invalid store atomic_chunk_shm"));
    }
    if let Kind::Store(Config::Yuanrong {
        request_timeout_ms, ..
    }) = &mut spec.kind
    {
        if *request_timeout_ms == Some(0) {
            *request_timeout_ms = None;
        }
    }
    Ok(spec)
}

/// Resolve the two sides separately before the loader stores a single,
/// role-neutral spec. Redact all parser errors at this boundary.
#[pyfunction]
#[pyo3(signature=(source, target, name, sender, receiver))]
pub(in crate::provider) fn validate_runtime_edge<'py>(
    source: u32,
    target: u32,
    name: &str,
    sender: Option<&Bound<'py, PyDict>>,
    receiver: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let validate = || -> PyResult<Option<Bound<'py, PyDict>>> {
        let tx = sender
            .map(|extra| claim(source, target, name, extra, true))
            .transpose()?;
        let rx = receiver
            .map(|extra| claim(source, target, name, extra, false))
            .transpose()?;
        let Some(primary) = sender.or(receiver) else {
            return Ok(None);
        };
        let merged = primary.copy()?;
        if let (Some(a), Some(b), Some(left), Some(right)) = (&tx, &rx, sender, receiver) {
            let identical = match (&a.kind, &b.kind) {
                #[cfg(feature = "control-zmq")]
                (Kind::Read(sender), Kind::Read(receiver)) => sender.same_edge(receiver),
                (a, b) => a == b,
            };
            if !identical
                || a.atomic != b.atomic
                || a.wakeups != b.wakeups
                || a.scope
                    .as_ref()
                    .zip(b.scope.as_ref())
                    .is_some_and(|(x, y)| x != y)
                || !same_credentials(left, right)?
            {
                return Ok(None);
            }
            for (key, value) in right.iter() {
                let key = key.extract::<&str>()?;
                match left.get_item(key)? {
                    None => merged.set_item(key, value)?,
                    Some(_) if key == "wakeup_scope" && a.scope.is_none() => {
                        merged.set_item(key, value)?
                    }
                    Some(prior)
                        if !normalized(&a.kind, key)
                            && (!prior.get_type().is(value.get_type()) || !prior.eq(&value)?) =>
                    {
                        return Ok(None)
                    }
                    Some(_) => {}
                }
            }
        }
        if let Some(Spec {
            kind:
                Kind::Store(Config::Yuanrong {
                    request_timeout_ms: None,
                    ..
                }),
            ..
        }) = tx.or(rx)
        {
            if merged.contains("request_timeout_ms")? {
                merged.del_item("request_timeout_ms")?;
            }
        }
        Ok(Some(merged))
    };
    match validate() {
        Ok(Some(options)) => Ok(options),
        _ => Err(PyValueError::new_err(format!(
            "invalid or conflicting provider settings, credentials or wakeup_scope for edge {source}->{target}"
        ))),
    }
}

fn digest(fields: impl Serialize) -> String {
    let encoded = serde_json::to_vec(&fields).expect("fixed scalar identity");
    format!("{:x}", Sha256::digest(encoded))
}

// RFC 3986 userinfo and registered names permit unreserved characters,
// sub-delimiters and exactly two hex digits after each percent sign.
fn valid_component(value: &str, userinfo: bool) -> bool {
    let mut bytes = value.bytes();
    while let Some(b) = bytes.next() {
        if b == b'%' {
            if !(0..2).all(|_| bytes.next().is_some_and(|c| c.is_ascii_hexdigit())) {
                return false;
            }
        } else if !(b.is_ascii_alphanumeric()
            || b"-._~!$&'()*+,;=".contains(&b)
            || userinfo && b == b':')
        {
            return false;
        }
    }
    !value.is_empty()
}

fn valid_authority_host(value: &str) -> bool {
    let port = |p: &str| {
        !p.is_empty()
            && p.bytes().all(|c| c.is_ascii_digit())
            && p.parse::<u16>().is_ok_and(|n| n != 0)
    };
    if let Some(ip) = value.strip_prefix('[') {
        return ip.split_once(']').is_some_and(|(addr, suffix)| {
            addr.parse::<std::net::Ipv6Addr>().is_ok()
                && (suffix.is_empty() || suffix.strip_prefix(':').is_some_and(port))
        });
    }
    let (host, service) = value
        .split_once(':')
        .map_or((value, None), |(h, p)| (h, Some(p)));
    valid_component(host, false) && service.is_none_or(port)
}

// URL user information, query strings and fragments may carry credentials.
// Never include them in telemetry, even hashed.
fn address(raw: &str, credentials: &mut bool) -> PyResult<String> {
    let start = raw
        .split_once("://")
        .filter(|(scheme, _)| {
            scheme.starts_with(|c: char| c.is_ascii_alphabetic())
                && scheme
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
        })
        .map_or(0, |(scheme, _)| scheme.len() + 3);
    let rest = &raw[start..];
    let (authority, suffix) = rest.split_at(rest.find(['/', '?', '#']).unwrap_or(rest.len()));
    // An @ after a delimiter may be malformed user information. Refuse
    // to hash a credential fragment or discard the actual service host.
    if suffix.contains('@') || authority.matches('@').count() > 1 {
        return Err(PyValueError::new_err(
            "ambiguous provider address, percent-encode reserved characters",
        ));
    }
    let host = match authority.split_once('@') {
        Some((user, host)) if valid_component(user, true) && valid_authority_host(host) => host,
        Some(_) => {
            return Err(PyValueError::new_err(
                "invalid provider address or user information",
            ))
        }
        None if start != 0 && authority.is_empty() => {
            return Err(PyValueError::new_err("missing provider host"))
        }
        None => authority,
    };
    let path = suffix.split(['?', '#']).next().unwrap_or_default();
    *credentials |= host.len() != authority.len() || path.len() != suffix.len();
    Ok(format!("{}{}{}", &raw[..start], host, path))
}

impl Identity {
    /// Direct NIXL listeners may bind an ephemeral port. Their receipts
    /// carry the per-publication contact. Both deployed peers must still
    /// agree on the edge, namespace, transfer backend and size contract.
    #[cfg(feature = "control-zmq")]
    pub(super) fn direct_nixl(
        edge: (u32, u32),
        scope: &str,
        backends: &[String],
        max_payload: usize,
    ) -> String {
        digest(("direct-nixl-v1", edge, scope, backends, max_payload))
    }

    pub(super) fn shared_memory(
        source: u32,
        target: u32,
        scope: &str,
        atomic: bool,
        wakeups: bool,
    ) -> Self {
        let edge = (1u8, "SharedMemoryConnector", source, target, scope);
        Self {
            shared: digest((edge, atomic)),
            local: digest((edge, wakeups)),
            credentials: false,
        }
    }

    pub fn new(
        name: &str,
        source: u32,
        target: u32,
        scope: &str,
        spec: &Spec,
        extra: &Bound<'_, PyDict>,
    ) -> PyResult<Self> {
        let edge = (1u8, name, source, target, scope);
        let mut credentials = has_credentials(extra)?;
        let (shared, local) = match &spec.kind {
            #[cfg(feature = "control-zmq")]
            Kind::Read(cfg) => {
                credentials = true;
                let receiver = extra
                    .get_item("receiver_host")?
                    .ok_or_else(|| PyValueError::new_err("missing ordered READ receiver"))?
                    .extract::<String>()?;
                let id = match &cfg.xgmi_hip {
                    Some(hash) => digest((edge, "ordered-xgmi-v1", cfg.settings(), receiver, hash)),
                    None => digest((edge, "ordered-read-v1", cfg.settings(), receiver)),
                };
                (id.clone(), id)
            }
            #[cfg(feature = "control-zmq")]
            Kind::Push(cfg) => {
                let peer = cfg
                    .receiver
                    .as_ref()
                    .ok_or_else(|| PyValueError::new_err("missing ordered receiver"))?;
                (
                    digest((
                        edge,
                        "ordered-paired-v1",
                        cfg.protocol.name(),
                        cfg.protocol.sdk_sha256(),
                        &cfg.bind.host,
                        cfg.bind.port,
                        &peer.host,
                        peer.port,
                        cfg.size,
                        cfg.slots,
                    )),
                    digest((edge, cfg.query, cfg.timeout)),
                )
            }
            #[cfg(feature = "control-zmq")]
            Kind::Nixl(cfg) => (
                digest((
                    edge,
                    "ordered-nixl-v1",
                    cfg.ordered_port,
                    &cfg.sender,
                    &cfg.backends,
                    cfg.max_payload,
                )),
                digest((
                    edge,
                    &cfg.bind,
                    &cfg.agent_name,
                    cfg.threads,
                    cfg.device.as_deref(),
                    cfg.lease,
                    cfg.transfer,
                    cfg.poll,
                    cfg.query,
                    cfg.handshake,
                    cfg.pool_bytes,
                    cfg.max_entries,
                    cfg.read_agents,
                )),
            ),
            Kind::Shm => {
                let identity =
                    Self::shared_memory(source, target, scope, spec.atomic, spec.wakeups);
                (identity.shared, identity.local)
            }
            Kind::Store(Config::Mooncake {
                host,
                metadata,
                master,
                segment,
                localbuf,
                proto,
                rdma,
            }) => (
                digest((
                    edge,
                    address(master, &mut credentials)?,
                    address(metadata, &mut credentials)?,
                    proto,
                )),
                digest((
                    edge,
                    address(host, &mut credentials)?,
                    segment,
                    localbuf,
                    rdma,
                )),
            ),
            Kind::Store(Config::Yuanrong {
                host,
                port,
                timeout_ms,
                request_timeout_ms,
            }) => (
                digest((edge, address(host, &mut credentials)?, port)),
                digest((edge, timeout_ms, request_timeout_ms.unwrap_or_default())),
            ),
        };
        Ok(Self {
            shared,
            local,
            credentials,
        })
    }
}
