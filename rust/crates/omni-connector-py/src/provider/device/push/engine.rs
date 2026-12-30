// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Mooncake 0.3.14 classic TCP protocol 2 waits for an ACK from the
//! remote session *after* applying the write. Protocol 1 does not.
//! Neither "tcp" alone nor successful initialization establishes this.

use super::{config::Contact, payload::Memory, Config};
use omni_connector_runtime::control::transfer::{Dispatch, Protocol, Region};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBool;
use std::sync::Arc;
use std::time::{Duration, Instant};

pub(super) fn tcp_v2() -> PyResult<()> {
    if std::env::var_os("MC_FORCE_TCP").as_deref() != Some(std::ffi::OsStr::new("1"))
        || std::env::var_os("MC_USE_TENT").is_some()
        || std::env::var_os("MC_TCP_PROTO").is_some_and(|s| s != "2")
    {
        return Err(PyValueError::new_err("Mooncake requires MC_FORCE_TCP=1, MC_USE_TENT unset and MC_TCP_PROTO unset or 2 before process startup"));
    }
    Ok(())
}

fn success(value: &Bound<'_, PyAny>) -> PyResult<()> {
    if value.is_instance_of::<PyBool>() || value.extract::<i64>()? != 0 {
        return Err(PyRuntimeError::new_err(
            "Mooncake transfer engine call failed",
        ));
    }
    Ok(())
}

pub(super) struct Engine {
    // Drop the engine before the final reference to registered memory.
    registration: Option<(Py<PyAny>, Arc<Memory>)>,
}

impl Engine {
    pub fn open(py: Python<'_>, config: &Config) -> PyResult<Self> {
        match config.protocol {
            Protocol::MooncakeTcpV2 => {
                tcp_v2()?;
                let version = py
                    .import("importlib.metadata")?
                    .call_method1("version", ("mooncake-transfer-engine",))?;
                if version.extract::<&str>()? != "0.3.14" {
                    return Err(PyValueError::new_err(
                        "native TCP requires mooncake-transfer-engine 0.3.14",
                    ));
                }
                let engine = super::profile::import(py, config.protocol)?
                    .getattr("TransferEngine")?
                    .call0()?;
                success(
                    &engine.call_method1(
                        "initialize",
                        (&config.bind.host, "P2PHANDSHAKE", "tcp", ""),
                    )?,
                )?;
                let port = engine.call_method0("get_rpc_port")?.extract::<u16>()?;
                let memory = Memory::new(py, config.size, port)?;
                let owner = Self {
                    registration: Some((engine.unbind(), memory)),
                };
                success(
                    &owner
                        .sdk(py)
                        .call_method1("register_memory", (owner.memory().base, config.size))?,
                )?;
                Ok(owner)
            }
        }
    }

    fn sdk<'py>(&self, py: Python<'py>) -> &Bound<'py, PyAny> {
        self.registration.as_ref().expect("active SDK").0.bind(py)
    }

    pub fn memory(&self) -> &Arc<Memory> {
        &self.registration.as_ref().expect("active registration").1
    }

    pub fn write(
        &self,
        py: Python<'_>,
        peer: &Contact,
        target: Region,
        source: Dispatch,
    ) -> PyResult<(Duration, Duration)> {
        let endpoint = format!("{}:{}", peer.host, target.port);
        let src = self.memory().base + source.offset() as u64;
        let start = Instant::now();
        let result = self.sdk(py).call_method1(
            "batch_transfer_sync_write",
            (
                endpoint,
                vec![src],
                vec![target.address()],
                vec![source.size()],
            ),
        )?;
        success(&result)?;
        let sdk = start.elapsed();
        let verify = Instant::now();
        let (_, digest) = self
            .memory()
            .snapshot(py, source.operation(), source.lease())?;
        let checked = verify.elapsed();
        source.complete(digest);
        Ok((sdk, checked))
    }

    pub fn close(mut self, py: Python<'_>) -> PyResult<()> {
        success(
            &self
                .sdk(py)
                .call_method1("unregister_memory", (self.memory().base,))?,
        )?;
        drop(self.registration.take());
        Ok(())
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        // No unregister or destructor may race an unconfirmed write,
        // including unwinding from the SDK or a failed deregistration.
        if let Some(registration) = self.registration.take() {
            std::mem::forget(registration);
        }
    }
}
