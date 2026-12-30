// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! The supervised XGMI profile never imports a descriptor as a raw pointer.
use super::{
    super::binary::{mapped, proc_bytes},
    config::Config,
};
use crate::xgmi as supervisor;
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyBool, PyBytes, PyList},
};
use std::{collections::BTreeSet, path::PathBuf, sync::Mutex, time::Instant};

static LOCAL_KEYS: Mutex<Vec<String>> = Mutex::new(Vec::new());

fn invalid() -> PyErr {
    PyValueError::new_err("invalid supervised MoRI XGMI device, allocation or peer")
}

pub(super) fn register_key(key: &str) -> PyResult<()> {
    let mut keys = LOCAL_KEYS.lock().map_err(|_| invalid())?;
    if !supervisor::live() || keys.len() == 2 || keys.iter().any(|k| k == key) {
        return Err(invalid());
    }
    keys.push(key.to_owned());
    Ok(())
}

// Torch may include a numeric build and a source revision. The library
// digest, not this ABI-family check, pins the loaded HIP implementation.
fn hip_72(version: &str) -> bool {
    if version == "7.2" {
        return true;
    }
    let Some(rest) = version.strip_prefix("7.2.") else {
        return false;
    };
    let build = match rest.split_once('-') {
        Some((build, revision))
            if !revision.is_empty() && revision.bytes().all(|c| c.is_ascii_hexdigit()) =>
        {
            build
        }
        Some(_) => return false,
        None => rest,
    };
    !build.is_empty() && build.bytes().all(|c| c.is_ascii_digit())
}

fn segment(torch: &Bound<'_, PyModule>, base: usize, size: usize) -> PyResult<()> {
    let cuda = torch.getattr("cuda")?;
    if !hip_72(
        torch
            .getattr("version")?
            .getattr("hip")?
            .extract::<&str>()?,
    ) || cuda.call_method0("device_count")?.extract::<usize>()? != 1
        || cuda
            .getattr("memory")?
            .call_method0("get_allocator_backend")?
            .extract::<&str>()?
            != "native"
    {
        return Err(invalid());
    }
    let mut found = false;
    for entry in cuda.call_method0("memory_snapshot")?.try_iter()? {
        let entry = entry?;
        if entry.get_item("address")?.extract::<usize>()? != base {
            continue;
        }
        if found
            || entry.get_item("device")?.extract::<usize>()? != 0
            || entry.get_item("is_expandable")?.extract::<bool>()?
            || !["total_size", "allocated_size", "active_size"]
                .iter()
                .all(|key| {
                    entry.get_item(*key).and_then(|x| x.extract::<usize>()).ok() == Some(size)
                })
        {
            return Err(invalid());
        }
        let blocks = entry.get_item("blocks")?;
        if blocks.len()? != 1 {
            return Err(invalid());
        }
        let block = blocks.get_item(0)?;
        if block.get_item("state")?.extract::<&str>()? != "active_allocated"
            || block.get_item("address")?.extract::<usize>()? != base
            || block.get_item("size")?.extract::<usize>()? != size
            || block.get_item("requested_size")?.extract::<usize>()? != size
        {
            return Err(invalid());
        }
        found = true;
    }
    if !found {
        return Err(invalid());
    }
    Ok(())
}

fn runtime(py: Python<'_>, digest: &str) -> PyResult<PathBuf> {
    let maps = proc_bytes(py, "/proc/self/maps")?;
    let mut paths = BTreeSet::new();
    for row in std::str::from_utf8(maps.as_bytes())
        .map_err(|_| invalid())?
        .lines()
        .filter(|line| line.contains("libamdhip64"))
    {
        let fields = row.split_ascii_whitespace().collect::<Vec<_>>();
        if fields.len() != 6 {
            return Err(invalid());
        }
        let path = PathBuf::from(fields[5]);
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(invalid)?;
        if !path.is_absolute() || !(name == "libamdhip64.so" || name.starts_with("libamdhip64.so."))
        {
            return Err(invalid());
        }
        paths.insert(path);
    }
    if paths.len() != 1 {
        return Err(invalid());
    }
    let path = paths.pop_first().ok_or_else(invalid)?;
    mapped(py, maps.as_bytes(), &path, digest)?;
    Ok(path)
}

/// HIP 7.2 hip_runtime_api.h:5761, driver_types.h:46. Both the Torch
/// allocation segment and HIP range must cover exactly this tensor.
pub(super) fn allocation(
    py: Python<'_>,
    cfg: &Config,
    tensor: &Bound<'_, PyAny>,
    base: usize,
    hash: &str,
) -> PyResult<()> {
    let torch = py.import("torch")?;
    if tensor
        .call_method0("untyped_storage")?
        .call_method0("data_ptr")?
        .extract::<usize>()?
        != base
        || tensor.call_method0("storage_offset")?.extract::<usize>()? != 0
    {
        return Err(invalid());
    }
    segment(&torch, base, cfg.size)?;
    let path = runtime(py, hash)?;
    let os = py.import("os")?;
    let flags =
        os.getattr("RTLD_NOLOAD")?.extract::<i32>()? | os.getattr("RTLD_NOW")?.extract::<i32>()?;
    let ffi = py.import("ctypes")?;
    let library = ffi.call_method1("CDLL", (&path, flags))?;
    let query = library.getattr("hipMemGetAddressRange")?;
    let address = ffi.getattr("c_void_p")?;
    let length = ffi.getattr("c_size_t")?;
    let pointer = ffi.getattr("POINTER")?;
    query.setattr("restype", ffi.getattr("c_int")?)?;
    query.setattr(
        "argtypes",
        PyList::new(
            py,
            [
                pointer.call1((&address,))?,
                pointer.call1((&length,))?,
                address.clone(),
            ],
        )?,
    )?;
    let actual = address.call0()?;
    let bytes = length.call0()?;
    let status = query.call1((
        ffi.call_method1("byref", (&actual,))?,
        ffi.call_method1("byref", (&bytes,))?,
        address.call1((base,))?,
    ))?;
    if status.is_instance_of::<PyBool>()
        || status.extract::<i32>()? != 0
        || actual.getattr("value")?.extract::<usize>()? != base
        || bytes.getattr("value")?.extract::<usize>()? != cfg.size
        || runtime(py, hash)? != path
    {
        return Err(invalid());
    }
    Ok(())
}

pub(super) fn create(
    py: Python<'_>,
    module: &Bound<'_, PyModule>,
    sdk: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let inner = sdk.getattr("_engine")?;
    let library = py.import("libmori_pybinds")?;
    if !inner.get_type().is(library.getattr("IOEngine")?)
        || std::env::var_os("MORI_NODE_ID").is_some()
        || std::env::var_os("MORI_IO_XGMI_SCATTER_GATHER_THRESHOLD").is_some()
    {
        return Err(invalid());
    }
    let backend = module.getattr("BackendType")?.getattr("XGMI")?;
    let options = module.call_method1("XgmiBackendConfig", (64, 64))?;
    // The pinned Python wrapper also attempts to JIT an optional copy
    // kernel. Use the binding itself and the single contiguous READ path.
    super::sdk::mori_ok(&inner.call_method1("CreateBackend", (backend, options))?)
}

pub(super) struct Device {
    pub stage: u32,
    incarnation: u64,
    bus: String,
}

pub(super) fn validate(
    engine: &Bound<'_, PyAny>,
    data: &Bound<'_, PyAny>,
    stage: u32,
    local: Option<&Device>,
) -> PyResult<Device> {
    let key = engine.getattr("key")?.extract::<String>()?;
    let owner = LOCAL_KEYS.lock().map_err(|_| invalid())?.contains(&key);
    let port = engine.getattr("port")?;
    let process = engine.getattr("pid")?;
    let incarnation = engine.getattr("incarnation")?;
    let bus = data.getattr("device_bus_id")?.extract::<String>()?;
    let ipc = data.getattr("ipc_handle")?.cast_into::<PyBytes>()?;
    let boot = std::fs::read_to_string("/proc/sys/kernel/random/boot_id")?;
    let hostname = engine
        .py()
        .import("socket")?
        .call_method0("gethostname")?
        .extract::<String>()?;
    if owner != local.is_none()
        || port.is_instance_of::<PyBool>()
        || port.extract::<u16>()? != 0
        || process.is_instance_of::<PyBool>()
        || process.extract::<u32>()? != supervisor::member(stage)?
        || incarnation.is_instance_of::<PyBool>()
        || incarnation.extract::<u64>()? == 0
        || bus.trim().is_empty()
        || ipc.as_bytes().len() != 64
        || !ipc.as_bytes().iter().any(|b| *b != 0)
        || boot.trim().is_empty()
        || engine.getattr("node_id")?.extract::<&str>()? != boot.trim()
        || hostname.is_empty()
        || engine.getattr("hostname")?.extract::<String>()? != hostname
    {
        return Err(invalid());
    }
    let incarnation = incarnation.extract::<u64>()?;
    if let Some(here) = local {
        if here.stage != stage + 1
            || here.incarnation == incarnation
            || here.bus == bus
            || process.extract::<u32>()? == std::process::id()
        {
            return Err(invalid());
        }
    }
    Ok(Device {
        stage,
        incarnation,
        bus,
    })
}

pub(super) fn wait(status: &Bound<'_, PyAny>, end: Instant) -> PyResult<()> {
    loop {
        let remaining = end.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(invalid());
        }
        // At <1ms WaitFor(0) polls once, unlike the unbounded Wait().
        // See pinned mori/io/common.hpp:249-263.
        let ms = remaining.as_millis().min(5) as u32;
        status.call_method1("WaitFor", (ms,))?;
        let pending = status.call_method0("InProgress")?.extract::<bool>()?;
        if Instant::now() >= end {
            return Err(invalid());
        }
        if !pending {
            return Ok(());
        }
    }
}
