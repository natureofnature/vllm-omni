// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Verify ABI, development source and actual mapped SDKs before registering
//! a byte. Binary identity does not qualify the platform for production.
use super::{
    super::binary::{mapped, proc_bytes},
    config::{Backend, Config},
};
use pyo3::{exceptions::PyValueError, prelude::*};
use std::path::{Path, PathBuf};

fn invalid() -> PyErr {
    PyValueError::new_err("native READ requires a pinned device, SDK and ABI")
}

pub(super) fn callable(value: &Bound<'_, PyAny>, names: &[&str]) -> PyResult<()> {
    for name in names {
        if !value.getattr(*name)?.is_callable() {
            return Err(invalid());
        }
    }
    Ok(())
}

fn location(module: &Bound<'_, PyModule>) -> PyResult<PathBuf> {
    Ok(module
        .getattr("__file__")?
        .extract::<PathBuf>()?
        .canonicalize()?)
}

fn source(py: Python<'_>, name: &str, expected: &Path, digest: &str) -> PyResult<()> {
    if location(&py.import(name)?)? != expected {
        return Err(invalid());
    }
    let file = py.import("io")?.call_method1("open", (expected, "rb"))?;
    let hash = py
        .import("hashlib")?
        .call_method1("file_digest", (&file, "sha256"));
    file.call_method0("close")?;
    if hash?.call_method0("hexdigest")?.extract::<&str>()? != digest {
        return Err(invalid());
    }
    Ok(())
}

pub(super) fn check_device(py: Python<'_>, cfg: &Config) -> PyResult<()> {
    let torch = py.import("torch")?;
    if cfg.backend == Backend::Yuanrong {
        py.import("torch_npu")?;
    } else if !torch.getattr("version")?.getattr("hip")?.is_truthy()? {
        return Err(invalid());
    }
    let device = torch.getattr(cfg.torch_device())?;
    if !device.call_method0("is_available")?.is_truthy()?
        || cfg.device >= device.call_method0("device_count")?.extract::<usize>()?
    {
        return Err(invalid());
    }
    device.call_method1("set_device", (cfg.device,))?;
    if device.call_method0("current_device")?.extract::<usize>()? != cfg.device {
        return Err(invalid());
    }
    let stream = device.call_method1("current_stream", (cfg.device,))?;
    callable(&stream, &["synchronize"])
}

pub(super) fn sdk<'py>(py: Python<'py>, cfg: &Config) -> PyResult<Bound<'py, PyModule>> {
    check_device(py, cfg)?;
    let version = py.import("importlib.metadata")?;
    let dist = if cfg.backend == Backend::Yuanrong {
        "openyuanrong-datasystem"
    } else {
        "amd_mori"
    };
    if version
        .call_method1("version", (dist,))?
        .extract::<&str>()?
        != cfg.version
    {
        return Err(invalid());
    }
    match cfg.backend {
        Backend::Yuanrong => {
            let sdk = py.import("yr.datasystem._transfer_engine")?;
            let file = location(&sdk)?;
            if file.file_name().and_then(|v| v.to_str())
                != Some("_transfer_engine.cpython-312-x86_64-linux-gnu.so")
            {
                return Err(invalid());
            }
            let root = file.parent().ok_or_else(invalid)?;
            source(
                py,
                "yr.datasystem",
                &root.join("__init__.py"),
                "b7d018ce5fbe2c2604b1c1cbe97540edca4852b52b996b7d383d17a9b5caabb4",
            )?;
            mapped(
                py,
                proc_bytes(py, "/proc/self/maps")?.as_bytes(),
                &file,
                &cfg.binary,
            )?;
            callable(&sdk, &["TransferEngine"])?;
            callable(
                &sdk.getattr("TransferEngine")?,
                &[
                    "initialize",
                    "get_rpc_port",
                    "register_memory",
                    "batch_transfer_sync_read",
                    "unregister_memory",
                    "finalize",
                ],
            )?;
            callable(&sdk.getattr("Result")?, &["is_error"])?;
            Ok(sdk)
        }
        Backend::Mori => {
            // In the pinned SDK a leading '0' permits an XGMI-only
            // substitution when no RDMA interface is active.
            if std::env::var_os("MORI_DISABLE_AUTO_XGMI")
                .is_some_and(|v| cfg.xgmi_hip.is_some() || v.as_encoded_bytes().starts_with(b"0"))
            {
                return Err(invalid());
            }
            let sdk = py.import("mori.io")?;
            if py
                .import("mori")?
                .getattr("__version__")?
                .extract::<&str>()?
                != cfg.version
            {
                return Err(invalid());
            }
            let library = py.import("libmori_pybinds")?;
            let file = location(&library)?;
            let root = file.parent().ok_or_else(invalid)?;
            if root.join("libmori_pybinds.so") != file {
                return Err(invalid());
            }
            for (name, path, hash) in [
                (
                    "mori",
                    "__init__.py",
                    "13d88d61136cc2630dd42825c8e6368626cd21232b2e6d3e8b3f28fbec595440",
                ),
                (
                    "mori.cpp",
                    "cpp/__init__.py",
                    "646a00bf18b6211facda0c2ee20e1fc7c7b14f94027d7dcaab70bf5cddc5e2f0",
                ),
                (
                    "mori.io",
                    "io/__init__.py",
                    "1ee2300023d36c9ae3a2b52c93b8eb7bef0cec16efd75b3cb91d55756cec1803",
                ),
                (
                    "mori.io.engine",
                    "io/engine.py",
                    "240216907120258d57107fa1151499cbc4934d8f4e33f19acd89bf8036ffde80",
                ),
            ] {
                source(py, name, &root.join(path), hash)?;
            }

            let maps = proc_bytes(py, "/proc/self/maps")?;
            mapped(py, maps.as_bytes(), &file, &cfg.binary)?;
            let [application, io] = cfg.mori_libraries.as_ref().ok_or_else(invalid)?;
            mapped(
                py,
                maps.as_bytes(),
                &root.join("libmori_application.so"),
                application,
            )?;
            mapped(py, maps.as_bytes(), &root.join("libmori_io.so"), io)?;
            let backend = if cfg.xgmi_hip.is_some() {
                callable(&library.getattr("IOEngine")?, &["CreateBackend"])?;
                callable(&library.getattr("TransferStatus")?, &["WaitFor"])?;
                "XgmiBackendConfig"
            } else {
                "RdmaBackendConfig"
            };
            callable(&sdk, &["IOEngine", "IOEngineConfig", backend])?;
            callable(
                &sdk.getattr("IOEngine")?,
                &[
                    "create_backend",
                    "get_engine_desc",
                    "register_torch_tensor",
                    "register_remote_engine",
                    "allocate_transfer_uid",
                    "batch_read",
                    "deregister_remote_engine",
                    "deregister_memory",
                    "remove_backend",
                ],
            )?;
            for name in ["EngineDesc", "MemoryDesc"] {
                let ty = sdk.getattr(name)?;
                if !ty.is(library.getattr(name)?) {
                    return Err(invalid());
                }
                callable(&ty, &["pack", "unpack"])?;
            }
            callable(
                &library.getattr("TransferStatus")?,
                &["Wait", "Failed", "InProgress", "Succeeded"],
            )?;
            Ok(sdk)
        }
    }
}
