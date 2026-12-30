// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! One-time startup projection. A producer listens on an edge/rank port,
//! while a KV receiver learns the sender address from each request.

use omni_connector_runtime::kv::Purpose;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict};

fn integer(value: &Bound<'_, PyAny>) -> PyResult<u32> {
    if !value.is_instance_of::<PyBool>() {
        if let Ok(n) = value.extract::<u32>() {
            return Ok(n);
        }
        if let Ok(raw) = value.extract::<&str>() {
            if let Ok(n) = raw.trim().parse::<u32>() {
                return Ok(n);
            }
        }
    }
    Err(PyValueError::new_err(
        "expected a non-negative integer transfer route field",
    ))
}

pub(in crate::provider) fn base(extra: &Bound<'_, PyDict>) -> PyResult<u32> {
    let Some(port) = extra.get_item("zmq_port")? else {
        return Ok(50051);
    };
    // Use the platform's standard environment expansion at configuration
    // time. The native route calculation validates the resulting integer.
    if port.extract::<&str>().is_ok() {
        let value = port
            .py()
            .import("os.path")?
            .call_method1("expandvars", (port,))?;
        integer(&value)
    } else {
        integer(&port)
    }
}

struct Route {
    purpose: Purpose,
    rank: u32,
    replica: u32,
    stage: u32,
}

impl Route {
    fn port(&self, extra: &Bound<'_, PyDict>) -> PyResult<u16> {
        let source = extra
            .get_item("from_stage")?
            .map(|s| integer(&s))
            .transpose()?
            .unwrap_or(self.stage);
        let base = base(extra)?;
        if base == 0 && matches!(self.purpose, Purpose::KvTransfer) {
            return Err(PyValueError::new_err(
                "native KV transfer requires a nonzero base port",
            ));
        }
        self.purpose
            .port(base, source, self.rank, self.replica)
            .map_err(PyValueError::new_err)
    }
}

pub(in crate::provider) fn project(
    extra: &Bound<'_, PyDict>,
    purpose: &str,
    rank: u32,
    replica: u32,
    request_scoped: bool,
) -> PyResult<()> {
    let stage = extra
        .get_item("stage_id")?
        .map(|s| integer(&s))
        .transpose()?
        .unwrap_or(0);
    let payload_only = purpose == "stage_payload";
    let purpose = match purpose {
        "request_forwarding" => Purpose::RequestForwarding,
        "kv_transfer" | "stage_payload" => Purpose::KvTransfer,
        "orchestrator" => Purpose::Orchestrator,
        _ => {
            return Err(PyValueError::new_err(
                "unsupported native connector purpose",
            ))
        }
    };
    let route = Route {
        purpose,
        rank,
        replica,
        stage,
    };
    if !extra
        .get_item("role")?
        .is_some_and(|r| r.eq("receiver").unwrap_or(false))
    {
        // A payload-only NIXL source can advertise a dynamically bound
        // port on each receipt. Fixed ports share the stage-owner range.
        if payload_only && (!extra.contains("zmq_port")? || base(extra)? == 0) {
            extra.set_item("zmq_port", 0)?;
            return Ok(());
        }
        extra.set_item("zmq_port", route.port(extra)?)?;
        return Ok(());
    }
    if !request_scoped {
        if !extra.contains("sender_host")? {
            if let Some(host) = extra.get_item("host")? {
                extra.set_item("sender_host", host)?;
            } else {
                extra.set_item("sender_host", "127.0.0.1")?;
            }
        }
        if !extra.contains("sender_zmq_port")? {
            extra.set_item("sender_zmq_port", route.port(extra)?)?;
        }
    }
    if extra.contains("zmq_port")? {
        extra.del_item("zmq_port")?;
    }
    if request_scoped && matches!(purpose, Purpose::KvTransfer) {
        return Ok(());
    }
    if let Some(config) = extra.get_item("outgoing")? {
        let outgoing = config.cast::<PyDict>()?;
        extra.set_item("zmq_port", route.port(outgoing)?)?;
        match outgoing.get_item("host")? {
            Some(host) => extra.set_item("host", host)?,
            None => extra.set_item("host", "auto")?,
        }
    }
    Ok(())
}

/// Both sides of a paired WRITE edge use the *sender's* shared base.
/// The reverse lookup listener is a separate fixed contact selected by
/// the deployment. It must never come from an incoming pull or prompt.
pub(in crate::provider) fn project_pair(
    extra: &Bound<'_, PyDict>,
    purpose: &str,
    rank: u32,
    replica: u32,
) -> PyResult<()> {
    let tp2 = extra.contains("paired_kv_layout")?;
    if extra.contains("_paired_kv_rank")? {
        return Err(PyValueError::new_err(
            "paired KV contacts were already projected",
        ));
    }
    if tp2
        && (purpose != "kv_transfer"
            || rank > 1
            || replica != 0
            || std::env::var("VLLM_OMNI_REPLICA_ID").is_ok_and(|id| id.parse::<u32>() != Ok(0))
            || !extra.contains("zmq_port")?)
    {
        return Err(PyValueError::new_err(
            "paired KV requires two local ranks and explicit contacts",
        ));
    }
    if (!tp2 && rank != 0) || replica != 0 {
        return Err(PyValueError::new_err(
            "paired transfer supports one rank per stage",
        ));
    }
    let purpose = match purpose {
        "stage_payload" | "kv_transfer" => Purpose::KvTransfer,
        "request_forwarding" => {
            if std::env::var("VLLM_OMNI_REPLICA_ID").is_ok_and(|id| id.parse::<u32>() != Ok(0))
                || extra.contains("atomic_chunk_shm")?
                || !extra.contains("zmq_port")?
                || base(extra)? == 0
            {
                return Err(PyValueError::new_err(
                    "ordered transfer needs a fixed base port and one local replica",
                ));
            }
            Purpose::RequestForwarding
        }
        _ => return Err(PyValueError::new_err("unsupported paired transfer purpose")),
    };
    let stage = extra
        .get_item("from_stage")?
        .map(|v| integer(&v))
        .transpose()?
        .ok_or_else(|| PyValueError::new_err("missing paired transfer source stage"))?;
    let port = Route {
        purpose,
        rank,
        replica,
        stage,
    }
    .port(extra)?;
    let role = extra
        .get_item("role")?
        .map(|v| v.extract::<String>())
        .transpose()?;
    if extra.contains("sender_host")?
        || extra.contains("sender_zmq_port")?
        || extra.contains("outgoing")?
    {
        return Err(PyValueError::new_err(
            "paired transfer uses one shared source declaration and a fixed callback",
        ));
    }
    let require = |key: &str| {
        extra
            .get_item(key)?
            .ok_or_else(|| PyValueError::new_err(format!("missing paired transfer {key}")))
    };
    let host = require("host")?;
    let callback_host = require("receiver_host")?;
    let callback_port = require("receiver_zmq_port")?;
    let callback_port = if tp2 {
        let source = Purpose::KvTransfer
            .port(base(extra)?, stage, 0, 0)
            .map_err(PyValueError::new_err)?;
        let callback = u16::try_from(integer(&callback_port)?)
            .map_err(|_| PyValueError::new_err("invalid paired KV callback port"))?;
        let last =
            |port| omni_connector_runtime::kv::rank_port(port, 1).map_err(PyValueError::new_err);
        let ports = [source, last(source)?, callback, last(callback)?];
        if stage != 0
            || integer(&require("to_stage")?)? != 1
            || callback == 0
            || ports
                .iter()
                .enumerate()
                .any(|(i, p)| ports[..i].contains(p))
            || host.extract::<&str>()? != "127.0.0.1"
            || callback_host.extract::<&str>()? != "127.0.0.1"
        {
            return Err(PyValueError::new_err(
                "paired KV requires four distinct loopback contacts on edge 0 to 1",
            ));
        }
        extra.set_item("_paired_kv_rank", rank)?;
        extra.set_item("receiver_zmq_port", ports[2 + rank as usize])?;
        require("receiver_zmq_port")?
    } else {
        callback_port
    };
    match role.as_deref() {
        Some("sender") => extra.set_item("zmq_port", port)?,
        Some("receiver") => {
            extra.set_item("sender_host", host)?;
            extra.set_item("sender_zmq_port", port)?;
            extra.set_item("host", callback_host)?;
            extra.set_item("zmq_port", callback_port)?;
            extra.del_item("receiver_host")?;
            extra.del_item("receiver_zmq_port")?;
        }
        _ => return Err(PyValueError::new_err("missing paired transfer direction")),
    }
    Ok(())
}

/// A cache READ has one sender listener and no reverse callback. Project
/// the same fixed contact on both sides before the provider is opened.
pub(in crate::provider) fn project_read(
    extra: &Bound<'_, PyDict>,
    purpose: &str,
    rank: u32,
    replica: u32,
) -> PyResult<()> {
    if purpose != "kv_transfer"
        || rank != 0
        || replica != 0
        || std::env::var("VLLM_OMNI_REPLICA_ID").is_ok_and(|id| id.parse::<u32>() != Ok(0))
    {
        return Err(PyValueError::new_err(
            "device READ requires a single-rank cache edge",
        ));
    }
    read_contact(extra, Purpose::KvTransfer)
}

pub(in crate::provider) fn project_ordered_read(extra: &Bound<'_, PyDict>) -> PyResult<()> {
    if std::env::var("VLLM_OMNI_REPLICA_ID").is_ok_and(|id| id.parse::<u32>() != Ok(0)) {
        return Err(PyValueError::new_err("ordered READ requires replica zero"));
    }
    read_contact(extra, Purpose::RequestForwarding)
}

fn read_contact(extra: &Bound<'_, PyDict>, purpose: Purpose) -> PyResult<()> {
    if !extra.contains("zmq_port")? || base(extra)? == 0 {
        return Err(PyValueError::new_err(
            "device READ requires a fixed source port",
        ));
    }
    let stage = extra
        .get_item("from_stage")?
        .map(|v| integer(&v))
        .transpose()?
        .ok_or_else(|| PyValueError::new_err("missing device READ source stage"))?;
    let port = Route {
        purpose,
        rank: 0,
        replica: 0,
        stage,
    }
    .port(extra)?;
    super::read::Config::project(extra, port)
}
