// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! One-time startup projection. A producer listens on an edge/rank port,
//! while a KV receiver learns the sender address from each request.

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

fn base(extra: &Bound<'_, PyDict>) -> PyResult<u32> {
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
    offset: u32,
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
        if source >= 16 {
            return Err(PyValueError::new_err("from_stage must be in [0, 16)"));
        }
        let value = u64::from(base(extra)?)
            + u64::from(self.offset)
            + u64::from(self.replica) * 1024
            + u64::from(self.rank) * 16
            + u64::from(source);
        u16::try_from(value)
            .ok()
            .filter(|v| *v != 0)
            .ok_or_else(|| PyValueError::new_err("resolved transfer port must be in [1, 65535]"))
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
    let offset = match purpose {
        "request_forwarding" => 0,
        "kv_transfer" => 100,
        "orchestrator" => 200,
        _ => {
            return Err(PyValueError::new_err(
                "unsupported native connector purpose",
            ))
        }
    };
    let route = Route {
        offset,
        rank,
        replica,
        stage,
    };
    if !extra
        .get_item("role")?
        .is_some_and(|r| r.eq("receiver").unwrap_or(false))
    {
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
