// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! The registered worker alone touches the SDK handle. Any exception
//! after submission is an unknown result, including a failed status.
use super::{
    config::{Backend, Config},
    memory::Memory,
    profile, xgmi,
};
use omni_connector_runtime::control::read::{Descriptor, Region, Registration};
use omni_connector_runtime::control::transfer::Lease;
use pyo3::{
    exceptions::PyRuntimeError,
    prelude::*,
    types::{PyBool, PyBytes, PyDict, PyList},
};
use std::{sync::Arc, time::Instant};

fn invalid() -> PyErr {
    PyRuntimeError::new_err(
        "native device READ SDK operation failed or returned an unexpected result",
    )
}

fn yr_ok(module: &Bound<'_, PyModule>, value: &Bound<'_, PyAny>) -> PyResult<()> {
    if !value.is_instance(&module.getattr("Result")?)?
        || value.call_method0("is_error")?.extract::<bool>()?
    {
        return Err(invalid());
    }
    Ok(())
}

pub(super) fn mori_ok(value: &Bound<'_, PyAny>) -> PyResult<()> {
    // v06bfcfcb engine.hpp declares setup and teardown methods void.
    if value.is_none() {
        return Ok(());
    }
    Err(invalid())
}

fn describe(
    module: &Bound<'_, PyModule>,
    engine: &Bound<'_, PyAny>,
    data: &Bound<'_, PyAny>,
    host: &str,
    key: &str,
    size: usize,
    xgmi: bool,
) -> PyResult<usize> {
    let address = data.getattr("data")?.extract::<usize>()?;
    if engine.getattr("key")?.extract::<&str>()? != key
        || engine.getattr("host")?.extract::<&str>()? != host
        || engine.getattr("port")?.is_instance_of::<PyBool>()
        || (engine.getattr("port")?.extract::<u16>()? == 0) != xgmi
        || data.getattr("engine_key")?.extract::<&str>()? != key
        || data.getattr("size")?.extract::<usize>()? != size
        || !data
            .getattr("loc")?
            .eq(module.getattr("MemoryLocationType")?.getattr("GPU")?)?
        || address == 0
        || !address.is_multiple_of(4096)
        || address.checked_add(size).is_none()
    {
        return Err(invalid());
    }
    Ok(address)
}

fn packed(value: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
    let bytes = value.call_method0("pack")?.cast_into::<PyBytes>()?;
    if bytes.as_bytes().is_empty() || bytes.as_bytes().len() > 128 * 1024 {
        return Err(invalid());
    }
    Ok(bytes.as_bytes().to_vec())
}

struct Owner {
    backend: Backend,
    memory: Arc<Memory>,
    module: Py<PyModule>,
    sdk: Py<PyAny>,
    local: Option<Py<PyAny>>,
    remote: Option<(Py<PyAny>, Py<PyAny>)>,
    status: Option<Py<PyAny>>,
    device: Option<xgmi::Device>,
    xgmi_exporter: bool,
}

pub(super) struct Engine {
    owner: Option<Owner>,
}

impl Engine {
    pub fn open(py: Python<'_>, cfg: &Config, epoch: &str) -> PyResult<(Self, Registration)> {
        let module = profile::sdk(py, cfg)?;
        let memory = Arc::new(Memory::allocate(py, cfg)?);
        let key = format!("omni-read-{epoch}");
        let supervised = cfg.xgmi_hip.is_some();
        if supervised {
            xgmi::register_key(&key)?;
        }
        let sdk = match cfg.backend {
            Backend::Yuanrong => module.call_method0("TransferEngine")?,
            Backend::Mori => {
                if py
                    .import("mori.cpp")?
                    .call_method0("io_sim_enabled")?
                    .extract::<bool>()?
                {
                    return Err(invalid());
                }
                let args = PyDict::new(py);
                args.set_item("host", &cfg.host)?;
                args.set_item("port", 0)?;
                let config = module.call_method("IOEngineConfig", (), Some(&args))?;
                module.call_method1("IOEngine", (&key, config))?
            }
        };
        let mut engine = Self {
            owner: Some(Owner {
                backend: cfg.backend,
                memory: memory.clone(),
                module: module.clone().unbind(),
                sdk: sdk.clone().unbind(),
                local: None,
                remote: None,
                status: None,
                device: None,
                xgmi_exporter: supervised && cfg.sender,
            }),
        };

        let descriptor = match cfg.backend {
            Backend::Yuanrong => {
                let result = sdk.call_method1(
                    "initialize",
                    (
                        format!("{}:0", cfg.host),
                        "ascend",
                        format!("npu:{}", cfg.device),
                    ),
                )?;
                yr_ok(&module, &result)?;
                let port = sdk.call_method0("get_rpc_port")?;
                if port.is_instance_of::<PyBool>() {
                    return Err(invalid());
                }
                let rpc_port = port.extract::<u16>()?;
                if rpc_port == 0 {
                    return Err(invalid());
                }
                yr_ok(
                    &module,
                    &sdk.call_method1("register_memory", (memory.base, cfg.size))?,
                )?;
                Descriptor::Yuanrong {
                    rpc_port,
                    base: memory.base,
                }
            }
            Backend::Mori => {
                if supervised {
                    xgmi::create(py, &module, &sdk)?;
                } else {
                    let rdma = module.getattr("BackendType")?.getattr("RDMA")?;
                    let mode = module.getattr("PollCqMode")?.getattr("POLLING")?;
                    let settings =
                        module.call_method1("RdmaBackendConfig", (1, -1, 1, mode, false))?;
                    mori_ok(&sdk.call_method1("create_backend", (rdma, settings))?)?;
                }
                let info = sdk.call_method0("get_engine_desc")?;
                let port = info.getattr("port")?;
                if info.getattr("key")?.extract::<&str>()? != key
                    || info.getattr("host")?.extract::<&str>()? != cfg.host
                    || port.is_instance_of::<PyBool>()
                    || (port.extract::<u16>()? == 0) != supervised
                {
                    return Err(invalid());
                }
                let local = sdk.call_method1("register_torch_tensor", (memory.tensor.bind(py),))?;
                engine.owner.as_mut().ok_or_else(invalid)?.local = Some(local.clone().unbind());
                if describe(
                    &module, &info, &local, &cfg.host, &key, cfg.size, supervised,
                )? != memory.base
                    || local.getattr("device_id")?.extract::<usize>()? != cfg.device
                {
                    return Err(invalid());
                }
                if supervised {
                    let stage = if cfg.sender { cfg.source } else { cfg.target };
                    engine.owner.as_mut().ok_or_else(invalid)?.device =
                        Some(xgmi::validate(&info, &local, stage, None)?);
                }
                Descriptor::Mori {
                    engine: packed(&info)?,
                    memory: packed(&local)?,
                }
            }
        };
        let registration = Registration {
            capacity: cfg.size,
            descriptor,
        };
        registration.validate()?;
        Ok((engine, registration))
    }

    pub fn memory(&self) -> &Arc<Memory> {
        &self.owner.as_ref().expect("open READ engine").memory
    }

    /// Remote descriptors are accepted only from a verified claim.
    /// Register once and keep them live, including on an uncertain call.
    pub fn prepare(
        &mut self,
        py: Python<'_>,
        host: &str,
        epoch: &str,
        region: &Region,
    ) -> PyResult<()> {
        let owner = self.owner.as_mut().ok_or_else(invalid)?;
        match (&region.registration.descriptor, owner.backend) {
            (Descriptor::Yuanrong { .. }, Backend::Yuanrong) => Ok(()),
            (Descriptor::Mori { engine, memory }, Backend::Mori) => {
                if owner.remote.is_some() {
                    return Ok(());
                }
                let module = owner.module.bind(py);
                let remote = module
                    .getattr("EngineDesc")?
                    .call_method1("unpack", (PyBytes::new(py, engine),))?;
                if remote.getattr("key")?.extract::<&str>()? != format!("omni-read-{epoch}") {
                    return Err(invalid());
                }
                let data = module
                    .getattr("MemoryDesc")?
                    .call_method1("unpack", (PyBytes::new(py, memory),))?;
                describe(
                    module,
                    &remote,
                    &data,
                    host,
                    &format!("omni-read-{epoch}"),
                    region.registration.capacity,
                    owner.device.is_some(),
                )?;
                if let Some(device) = &owner.device {
                    if region.registration.capacity != owner.memory.bytes {
                        return Err(invalid());
                    }
                    xgmi::validate(
                        &remote,
                        &data,
                        device.stage.checked_sub(1).ok_or_else(invalid)?,
                        Some(device),
                    )?;
                }
                owner.remote = Some((remote.clone().unbind(), data.unbind()));
                mori_ok(
                    &owner
                        .sdk
                        .bind(py)
                        .call_method1("register_remote_engine", (remote,))?,
                )
            }
            _ => Err(invalid()),
        }
    }

    pub fn read(
        &mut self,
        py: Python<'_>,
        cfg: &Config,
        dst: &Lease,
        src: &Region,
        end: Instant,
        grant: impl FnOnce() -> bool,
    ) -> PyResult<bool> {
        let owner = self.owner.as_mut().ok_or_else(invalid)?;
        let sdk = owner.sdk.bind(py);
        let n = dst.size();
        match &src.registration.descriptor {
            Descriptor::Yuanrong { rpc_port, base } => {
                let target = format!("{}:{rpc_port}", cfg.origin);
                let address = owner
                    .memory
                    .base
                    .checked_add(dst.offset())
                    .ok_or_else(invalid)?;
                let origin = base.checked_add(src.offset).ok_or_else(invalid)?;
                let submit = sdk.getattr("batch_transfer_sync_read")?;
                let args = (target, vec![address], vec![origin], vec![n]).into_pyobject(py)?;
                if !grant() {
                    return Ok(false);
                }
                let result = submit.call1(args)?;
                owner.status = Some(result.clone().unbind());
                yr_ok(owner.module.bind(py), &result)?;
            }
            Descriptor::Mori { .. } => {
                let local = owner.local.as_ref().ok_or_else(invalid)?.bind(py);
                let remote = owner.remote.as_ref().ok_or_else(invalid)?.1.bind(py);
                let uid = sdk.call_method0("allocate_transfer_uid")?;
                let submit = sdk.getattr("batch_read")?;
                let args = (
                    vec![local],
                    vec![vec![dst.offset()]],
                    vec![remote],
                    vec![vec![src.offset]],
                    vec![vec![n]],
                    vec![uid],
                )
                    .into_pyobject(py)?;
                if !grant() {
                    return Ok(false);
                }
                let returned = submit.call1(args)?;
                owner.status = Some(returned.clone().unbind());
                let statuses = returned.cast_into::<PyList>()?;
                if statuses.len() != 1 {
                    return Err(invalid());
                }
                let status = statuses.get_item(0)?;
                if owner.device.is_some() {
                    xgmi::wait(&status, end)?;
                } else {
                    status.call_method0("Wait")?;
                }
                if status.call_method0("InProgress")?.extract::<bool>()?
                    || status.call_method0("Failed")?.extract::<bool>()?
                    || !status.call_method0("Succeeded")?.extract::<bool>()?
                {
                    return Err(invalid());
                }
            }
        }
        owner.memory.sync(py)?;
        drop(owner.status.take());
        Ok(true)
    }

    pub fn close(mut self, py: Python<'_>) -> PyResult<()> {
        let owner = self.owner.as_ref().ok_or_else(invalid)?;
        if owner.xgmi_exporter && crate::xgmi::exposed() {
            // Drop intentionally keeps the entire registration rooted.
            // MoRI cannot prove remote HIP mappings were closed. Only
            // the guard's process exit after every importer is safe.
            return Ok(());
        }
        let sdk = owner.sdk.bind(py);
        let module = owner.module.bind(py);
        match owner.backend {
            Backend::Yuanrong => {
                yr_ok(
                    module,
                    &sdk.call_method1("unregister_memory", (owner.memory.base,))?,
                )?;
                yr_ok(module, &sdk.call_method0("finalize")?)?;
            }
            Backend::Mori => {
                if let Some((remote, _)) = &owner.remote {
                    mori_ok(&sdk.call_method1("deregister_remote_engine", (remote.bind(py),))?)?;
                }
                let local = owner.local.as_ref().ok_or_else(invalid)?;
                mori_ok(&sdk.call_method1("deregister_memory", (local.bind(py),))?)?;
                let kind = if owner.device.is_some() {
                    "XGMI"
                } else {
                    "RDMA"
                };
                let backend = module.getattr("BackendType")?.getattr(kind)?;
                mori_ok(&sdk.call_method1("remove_backend", (backend,))?)?;
            }
        }
        drop(self.owner.take());
        Ok(())
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        // Preserve both local and remote handles even on a failed
        // unregister or an exception unwinding through the SDK.
        if let Some(owner) = self.owner.take() {
            std::mem::forget(owner)
        }
    }
}
