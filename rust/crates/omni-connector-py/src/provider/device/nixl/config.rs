// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use omni_connector_runtime::control::{address, identifier, Limits};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict};
use std::time::Duration;

#[derive(Clone, PartialEq, Eq)]
pub(crate) struct Config {
    pub backends: Vec<String>,
    pub threads: u32,
    pub agent_name: Option<String>,
    pub bind: Option<(String, u16)>,
    pub sender: Option<(String, u16)>,
    pub ordered_port: Option<u16>,
    pub device: Option<String>,
    pub memory: Option<String>,
    pub lease: Duration,
    pub transfer: Duration,
    pub poll: Duration,
    pub query: Duration,
    pub handshake: Duration,
    pub max_entries: usize,
    pub read_agents: usize,
    pub pool_bytes: usize,
    pub max_payload: usize,
}

fn number(extra: &Bound<'_, PyDict>, key: &str, default: usize, maximum: usize) -> PyResult<usize> {
    let Some(value) = extra.get_item(key)? else {
        return Ok(default);
    };
    let n = if value.is_instance_of::<PyBool>() {
        None
    } else if let Ok(s) = value.extract::<&str>() {
        s.parse().ok()
    } else {
        value.extract::<usize>().ok()
    };
    n.filter(|n| *n > 0 && *n <= maximum)
        .ok_or_else(|| PyValueError::new_err(format!("invalid NIXL {key}")))
}

fn seconds(extra: &Bound<'_, PyDict>, key: &str, env: &str, default: f64) -> PyResult<Duration> {
    let value = if let Some(s) = (!env.is_empty())
        .then(|| std::env::var(env).ok())
        .flatten()
        .filter(|s| !s.is_empty())
    {
        s.parse().ok()
    } else if let Some(v) = extra.get_item(key)? {
        if v.is_instance_of::<PyBool>() {
            None
        } else if let Ok(s) = v.extract::<&str>() {
            s.parse().ok()
        } else {
            v.extract::<f64>().ok()
        }
    } else {
        Some(default)
    };
    value
        .and_then(|v| Duration::try_from_secs_f64(v).ok())
        .filter(|v| !v.is_zero() && v.as_secs() <= i32::MAX as u64)
        .ok_or_else(|| PyValueError::new_err(format!("invalid NIXL {key}")))
}

pub(super) fn port(value: &Bound<'_, PyAny>, allow_zero: bool) -> PyResult<u16> {
    let n = if value.is_instance_of::<PyBool>() {
        None
    } else if let Ok(s) = value.extract::<&str>() {
        s.parse().ok()
    } else {
        value.extract::<u16>().ok()
    };
    n.filter(|n| *n != 0 || allow_zero)
        .ok_or_else(|| PyValueError::new_err("invalid control port"))
}

pub(super) fn endpoint(
    extra: &Bound<'_, PyDict>,
    host: &str,
    service: &str,
) -> PyResult<Option<(String, u16)>> {
    let host = extra.get_item(host)?.filter(|v| !v.is_none());
    let service = extra.get_item(service)?.filter(|v| !v.is_none());
    match (host, service) {
        (None, None) => Ok(None),
        (Some(h), Some(p)) => {
            let h = h.extract::<String>()?;
            let p = port(&p, false)?;
            address(&h, p)?;
            Ok(Some((h, p)))
        }
        _ => Err(PyValueError::new_err("incomplete NIXL sender endpoint")),
    }
}

fn configured_sender(extra: &Bound<'_, PyDict>) -> PyResult<Option<(String, u16)>> {
    if let Some(value) = extra.get_item("sender_host")?.filter(|v| !v.is_none()) {
        let host = value.extract::<&str>()?;
        if host.eq_ignore_ascii_case("auto") || matches!(host, "" | "*" | "0.0.0.0" | "::") {
            // A wildcard names the local binding policy. It does not
            // identify a concrete host to which a receiver can connect.
            if let Some(value) = extra.get_item("sender_zmq_port")?.filter(|v| !v.is_none()) {
                port(&value, false)?;
            }
            return Ok(None);
        }
    }
    endpoint(extra, "sender_host", "sender_zmq_port")
}

impl Config {
    pub fn parse(extra: &Bound<'_, PyDict>) -> PyResult<Self> {
        let string = |key: &str| -> PyResult<Option<String>> {
            extra
                .get_item(key)?
                .filter(|v| !v.is_none())
                .map(|v| v.extract())
                .transpose()
        };
        let role = string("role")?.unwrap_or_else(|| "auto".to_owned());
        let backends = match extra.get_item("backends")? {
            Some(v) if v.extract::<&str>().is_ok() => vec![v.extract::<String>()?],
            Some(v) => v.extract::<Vec<String>>()?,
            None => vec!["UCX".to_owned()],
        };
        if backends.is_empty() || backends.iter().any(|b| b.trim().is_empty()) {
            return Err(PyValueError::new_err("expected one or more NIXL backends"));
        }
        let bind = match extra.get_item("zmq_port")? {
            Some(p) if !p.is_none() => Some(port(&p, true)?),
            _ if role == "receiver" => None,
            _ => Some(0),
        };
        let bind = if let Some(port) = bind {
            let host = string("host")?.unwrap_or_else(|| "auto".to_owned());
            if !matches!(host.as_str(), "auto" | "*" | "" | "0.0.0.0" | "::") {
                address(&host, port)?;
            }
            Some((host, port))
        } else {
            None
        };
        let handshake = number(extra, "handshake_timeout_ms", 5000, i32::MAX as usize)?;
        let query = number(
            extra,
            "metadata_query_timeout_ms",
            handshake.min(10),
            i32::MAX as usize,
        )?;
        let memory = string("memory_type")?;
        if memory
            .as_deref()
            .is_some_and(|v| !matches!(v, "DRAM" | "VRAM"))
        {
            return Err(PyValueError::new_err("unsupported NIXL memory type"));
        }
        let max_payload = number(
            extra,
            "max_payload_bytes",
            1usize << 30,
            isize::MAX as usize,
        )?;
        let pool_bytes = number(extra, "max_pinned_bytes", 8usize << 30, isize::MAX as usize)?;
        Ok(Self {
            backends,
            bind,
            memory,
            sender: configured_sender(extra)?,
            ordered_port: None,
            agent_name: string("agent_name")?,
            threads: number(extra, "num_threads", 4, i32::MAX as usize)? as u32,
            device: extra
                .get_item("receive_device")?
                .filter(|d| !d.is_none())
                .map(|d| d.str()?.extract())
                .transpose()?,
            lease: seconds(extra, "lease_seconds", "VLLM_OMNI_NIXL_LEASE_S", 3600.0)?,
            transfer: seconds(
                extra,
                "transfer_timeout_s",
                "VLLM_OMNI_NIXL_XFER_TIMEOUT_S",
                300.0,
            )?,
            poll: seconds(extra, "poll_interval_s", "", 0.001)?,
            handshake: Duration::from_millis(handshake as u64),
            query: Duration::from_millis(query as u64),
            max_entries: number(extra, "max_pending_transfers", 4096, 1 << 20)?,
            read_agents: number(extra, "max_read_agents", 16, 256)?,
            max_payload,
            pool_bytes,
        })
    }

    pub fn limits(&self) -> Limits {
        Limits {
            bytes: self.pool_bytes,
            entries: self.max_entries,
        }
    }

    pub fn agent_id(&self) -> PyResult<String> {
        Ok(match &self.agent_name {
            Some(name) => name.clone(),
            None => identifier()?,
        })
    }
}
