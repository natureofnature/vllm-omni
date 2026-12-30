// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use omni_connector_runtime::control::{
    address,
    transfer::{Protocol, PAGE},
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict};
use std::net::Ipv4Addr;
use std::time::Duration;

#[derive(Clone, PartialEq, Eq)]
pub(crate) struct Contact {
    pub host: String,
    pub port: u16,
}

#[derive(Clone, PartialEq, Eq)]
pub(crate) struct Config {
    pub cache: Option<Box<super::cache::Pair>>,
    pub bind: Contact,
    pub sender: Option<Contact>,
    pub receiver: Option<Contact>,
    pub size: usize,
    pub slots: usize,
    pub ttl: Duration,
    pub timeout: Duration,
    pub query: Duration,
    pub protocol: Protocol,
}

fn number(extra: &Bound<'_, PyDict>, name: &str, default: usize, max: usize) -> PyResult<usize> {
    let value = match extra.get_item(name)? {
        Some(v) if v.is_instance_of::<PyBool>() => None,
        Some(v) => v
            .extract::<usize>()
            .ok()
            .or_else(|| v.extract::<&str>().ok()?.parse().ok()),
        None => Some(default),
    };
    value
        .filter(|n| *n > 0 && *n <= max)
        .ok_or_else(|| PyValueError::new_err(format!("invalid native transfer {name}")))
}

fn field(extra: &Bound<'_, PyDict>, name: &str) -> PyResult<Option<String>> {
    extra
        .get_item(name)?
        .filter(|v| !v.is_none())
        .map(|v| v.extract())
        .transpose()
}

fn contact(extra: &Bound<'_, PyDict>, host: &str, port: &str) -> PyResult<Option<Contact>> {
    let Some(host) = field(extra, host)? else {
        if extra.get_item(port)?.is_none_or(|n| n.is_none()) {
            return Ok(None);
        }
        return Err(PyValueError::new_err("missing paired transfer host"));
    };
    if !host
        .parse::<Ipv4Addr>()
        .is_ok_and(|ip| !ip.is_unspecified() && !ip.is_broadcast() && !ip.is_multicast())
    {
        return Err(PyValueError::new_err(
            "native transfer requires a concrete IPv4 address",
        ));
    }
    let port = number(extra, port, 0, u16::MAX as usize)? as u16;
    address(&host, port)?;
    Ok(Some(Contact { host, port }))
}

impl Config {
    pub fn parse(extra: &Bound<'_, PyDict>) -> PyResult<Self> {
        if field(extra, "protocol")?.as_deref() != Some("tcp")
            || field(extra, "memory_pool_device")?.is_some_and(|s| s != "cpu")
            || field(extra, "device_name")?.is_some_and(|s| !s.is_empty())
        {
            return Err(PyValueError::new_err(
                "native Mooncake transfer requires explicit protocol=tcp and a CPU pool",
            ));
        }
        let bind = contact(extra, "host", "zmq_port")?
            .ok_or_else(|| PyValueError::new_err("missing local transfer contact"))?;
        let sender = contact(extra, "sender_host", "sender_zmq_port")?;
        let receiver = contact(extra, "receiver_host", "receiver_zmq_port")?;
        let role = field(extra, "role")?.unwrap_or_else(|| "auto".to_string());
        let direction = match role.as_str() {
            "sender" => receiver.is_some() && sender.is_none(),
            "receiver" => sender.is_some() && receiver.is_none(),
            "auto" => sender.is_some() || receiver.is_some(),
            _ => false,
        };
        if !direction
            || sender
                .iter()
                .chain(receiver.iter())
                .any(|peer| peer.host != bind.host || peer.port == bind.port)
        {
            return Err(PyValueError::new_err(
                "expected same-host transfer peers with distinct ports for the configured direction",
            ));
        }
        let size = number(
            extra,
            "memory_pool_size",
            1 << 30,
            isize::MAX as usize - PAGE,
        )?;
        if size < 2 * PAGE || !size.is_multiple_of(PAGE) {
            return Err(PyValueError::new_err(
                "native memory_pool_size must be page aligned and at least 8192",
            ));
        }
        let ttl = match extra.get_item("buffer_ttl_seconds")? {
            Some(n) if n.is_instance_of::<PyBool>() => None,
            Some(n) => n
                .extract::<f64>()
                .ok()
                .and_then(|s| Duration::try_from_secs_f64(s).ok()),
            None => Some(Duration::from_secs(300)),
        }
        .filter(|d| !d.is_zero() && d.as_secs() <= u32::MAX as u64)
        .ok_or_else(|| PyValueError::new_err("invalid buffer_ttl_seconds"))?;
        let mut cfg = Self {
            cache: None,
            bind,
            sender,
            receiver,
            size,
            ttl,
            protocol: Protocol::MooncakeTcpV2,
            slots: number(extra, "max_pending_transfers", 1024, 65536)?,
            timeout: Duration::from_millis(number(
                extra,
                "transfer_timeout_ms",
                30000,
                i32::MAX as usize,
            )? as u64),
            query: Duration::from_millis(number(extra, "control_timeout_ms", 250, 60000)? as u64),
        };
        cfg.cache = super::cache::Pair::parse(extra, &cfg)?.map(Box::new);
        Ok(cfg)
    }
}
