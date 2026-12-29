// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Validate descriptor topology before allocating or registering anything.
//! Only the invoking thread accesses tensors, devices and streams.

use super::super::{Buffers, Pool, Reservation};
use super::config::Config;
use super::payload::{self, Format, MAX_TENSORS};
use crate::codec;
use omni_connector_runtime::control::{Book, Charge, MAX_METADATA};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyInt, PyList, PyTuple};
use std::collections::HashSet;
use std::sync::Arc;

type Region = (usize, usize, usize);

#[derive(Default)]
pub(super) struct Group {
    pub memory: String,
    pub indices: Vec<usize>,
    pub regions: Vec<Region>,
}

impl Group {
    pub fn registration(&self) -> Vec<(usize, usize, usize, &'static str)> {
        self.regions
            .iter()
            .map(|&(addr, n, dev)| (addr, n, dev, ""))
            .collect()
    }
}

pub(super) struct Outgoing {
    pub charge: Charge,
    pub buffers: Buffers,
    pub metadata: Py<PyDict>,
    pub groups: Vec<Group>,
}

pub(super) struct Read {
    pub local: Group,
    pub remote_memory: String,
    pub remote: Vec<Region>,
}

pub(super) struct Incoming {
    pub format: Format,
    pub buffers: Buffers,
    pub reads: Vec<Read>,
    pub agent: Py<PyBytes>,
}

fn invalid() -> PyErr {
    PyValueError::new_err("invalid NIXL tensor spec, descriptor group or byte size")
}

fn integer(value: &Bound<'_, PyAny>) -> PyResult<usize> {
    if !value.is_instance_of::<PyInt>() || value.is_instance_of::<PyBool>() {
        return Err(invalid());
    }
    value.extract::<usize>().map_err(|_| invalid())
}

pub(super) fn field<'py>(data: &Bound<'py, PyDict>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    data.get_item(name)?.ok_or_else(invalid)
}

fn list<'py>(data: &Bound<'py, PyDict>, name: &str, limit: usize) -> PyResult<Bound<'py, PyList>> {
    let values = field(data, name)?.cast_into::<PyList>()?;
    if values.len() > limit {
        return Err(invalid());
    }
    Ok(values)
}

fn tensor_size(t: &Bound<'_, PyAny>) -> PyResult<usize> {
    t.call_method0("numel")?
        .extract::<usize>()?
        .checked_mul(t.call_method0("element_size")?.extract()?)
        .ok_or_else(invalid)
}

fn memory(device: &str, config: &Config, header: bool) -> PyResult<&'static str> {
    let kind = match device.split(':').next() {
        Some("cpu") => "DRAM",
        Some("cuda" | "xpu" | "npu" | "hpu" | "musa" | "privateuseone") => "VRAM",
        _ => return Err(invalid()),
    };
    if !header && config.memory.as_deref().is_some_and(|v| v != kind) {
        return Err(PyValueError::new_err(
            "memory_type does not match the tensor device",
        ));
    }
    Ok(kind)
}

pub(super) fn validate_device(py: Python<'_>, config: &Config) -> PyResult<()> {
    let Some(target) = &config.device else {
        return Ok(());
    };
    let torch = py.import("torch")?;
    let device = torch.call_method1("device", (target,))?;
    let kind = device.getattr("type")?.extract::<String>()?;
    if memory(&kind, config, false)? == "VRAM" {
        let backend = torch.getattr(kind.as_str())?;
        let index = device.getattr("index")?;
        if !backend.call_method0("is_available")?.is_truthy()?
            || (!index.is_none()
                && index.extract::<usize>()?
                    >= backend.call_method0("device_count")?.extract::<usize>()?)
        {
            return Err(PyValueError::new_err("unavailable NIXL receive device"));
        }
    }
    Ok(())
}

fn local_region(
    t: &Bound<'_, PyAny>,
    size: usize,
    config: &Config,
    header: bool,
) -> PyResult<(&'static str, Region)> {
    let device = t.getattr("device")?.getattr("type")?.extract::<String>()?;
    let kind = memory(&device, config, header)?;
    let addr = t.call_method0("data_ptr")?.extract::<usize>()?;
    if addr == 0
        || addr.checked_add(size).is_none()
        || !t.call_method0("is_contiguous")?.is_truthy()?
        || tensor_size(t)? != size
    {
        return Err(invalid());
    }
    let index = if kind == "DRAM" {
        0
    } else {
        t.call_method0("get_device")?.extract()?
    };
    Ok((kind, (addr, size, index)))
}

fn wait_streams(py: Python<'_>, tensors: &[Py<PyAny>]) -> PyResult<()> {
    let mut seen = HashSet::new();
    for tensor in tensors {
        let device = tensor.bind(py).getattr("device")?;
        if !device.getattr("type")?.eq("cpu")? && seen.insert(device.str()?.extract::<String>()?) {
            py.import("torch")?
                .getattr("accelerator")?
                .call_method1("current_stream", (device,))?
                .call_method0("synchronize")?;
        }
    }
    Ok(())
}

fn width(dtype: &str) -> PyResult<usize> {
    codec::tensor_width(dtype.strip_prefix("torch.").unwrap_or(dtype))
}

fn checked_size(shape: &[usize], dtype: &str) -> PyResult<usize> {
    if shape.len() > 64 {
        return Err(invalid());
    }
    let n = shape
        .iter()
        .try_fold(width(dtype)?, |n, dim| n.checked_mul((*dim).max(1)))
        .ok_or_else(invalid)?;
    if n > isize::MAX as usize {
        return Err(invalid());
    }
    Ok(if shape.contains(&0) { 0 } else { n })
}

pub(super) enum Source<'a, 'py> {
    Direct(&'a Bound<'py, PyAny>),
    Frame(&'a [u8], super::Frame),
}

pub(super) fn outgoing(
    py: Python<'_>,
    config: &Config,
    pool: &Arc<Pool>,
    book: &Book,
    key: &str,
    data: Source<'_, '_>,
    bind: &(String, u16),
) -> PyResult<Outgoing> {
    let ((format, originals), frame) = match data {
        Source::Direct(data) => (payload::split(py, data)?, None),
        Source::Frame(raw, frame) => {
            if raw.len() != frame.charge.size() {
                return Err(invalid());
            }
            (
                (Format::Object, vec![payload::header(py, raw)?]),
                Some(frame),
            )
        }
    };
    let total = originals.iter().try_fold(0usize, |n, t| {
        n.checked_add(tensor_size(t.bind(py))?)
            .filter(|n| *n <= config.max_payload)
            .ok_or_else(invalid)
    })?;
    let (reservation, charge) = match frame {
        Some(frame) => (frame.reservation, frame.charge),
        None => (pool.reserve(total)?, book.reserve(key, total)?),
    };
    let mut tensors = Vec::with_capacity(originals.len());
    let mut groups: Vec<Group> = Vec::new();
    let py_specs = PyList::empty(py);
    let clone_options = PyDict::new(py);
    clone_options.set_item(
        "memory_format",
        py.import("torch")?.getattr("contiguous_format")?,
    )?;
    let mut size = 0usize;
    for (i, original) in originals.into_iter().enumerate() {
        let value = original.bind(py);
        let dtype = value.getattr("dtype")?.str()?.extract::<String>()?;
        let shape = value.getattr("shape")?.extract::<Vec<usize>>()?;
        let bytes = checked_size(&shape, &dtype)?;
        size = size
            .checked_add(bytes)
            .filter(|n| *n <= total)
            .ok_or_else(invalid)?;
        // Tensor inputs can alias each other and earlier publications.
        // The private header was already copied by payload::split.
        let tensor = if i == 0 && format != Format::Tensors {
            value.clone()
        } else {
            value
                .call_method0("detach")?
                .call_method("clone", (), Some(&clone_options))?
        };
        if tensor_size(&tensor)? != bytes {
            return Err(invalid());
        }
        let spec = PyDict::new(py);
        spec.set_item("shape", shape)?;
        spec.set_item("dtype", dtype)?;
        spec.set_item("device", tensor.getattr("device")?.str()?)?;
        spec.set_item("size", bytes)?;
        py_specs.append(spec)?;
        if bytes != 0 {
            let (kind, region) =
                local_region(&tensor, bytes, config, i == 0 && format != Format::Tensors)?;
            let index = groups
                .iter()
                .position(|g| g.memory == kind)
                .unwrap_or_else(|| {
                    groups.push(Group {
                        memory: kind.into(),
                        ..Group::default()
                    });
                    groups.len() - 1
                });
            groups[index].indices.push(i);
            groups[index].regions.push(region);
        }
        tensors.push(tensor.unbind());
    }
    if size != total {
        return Err(invalid());
    }
    wait_streams(py, &tensors)?;
    let descriptors = PyList::empty(py);
    for g in &groups {
        let group = PyDict::new(py);
        group.set_item("memory_type", &g.memory)?;
        group.set_item("tensor_indices", &g.indices)?;
        group.set_item("regions", g.registration())?;
        descriptors.append(group)?;
    }
    let metadata = PyDict::new(py);
    metadata.set_item("schema_version", 1)?;
    metadata.set_item("kind", format.name())?;
    metadata.set_item("generation", charge.generation())?;
    metadata.set_item("tensor_specs", py_specs)?;
    metadata.set_item("descriptor_groups", descriptors)?;
    metadata.set_item("size", size)?;
    metadata.set_item("sender_host", &bind.0)?;
    metadata.set_item("sender_zmq_port", bind.1)?;
    Ok(Outgoing {
        buffers: Buffers {
            tensors,
            reservation,
        },
        charge,
        metadata: metadata.unbind(),
        groups,
    })
}

struct Spec {
    shape: Vec<usize>,
    dtype: String,
    device: String,
    bytes: usize,
}

impl Spec {
    fn parse(value: Bound<'_, PyAny>) -> PyResult<Self> {
        let spec = value.cast::<PyDict>()?;
        let shape = list(spec, "shape", 64)?
            .iter()
            .map(|d| integer(&d))
            .collect::<PyResult<Vec<_>>>()?;
        let dtype = field(spec, "dtype")?.extract::<String>()?;
        let dtype = dtype.strip_prefix("torch.").unwrap_or(&dtype).to_owned();
        let device = spec
            .get_item("device")?
            .filter(|v| !v.is_none())
            .map(|v| v.extract::<String>())
            .transpose()?
            .unwrap_or_else(|| "cpu".into());
        let bytes = checked_size(&shape, &dtype)?;
        if bytes != integer(&field(spec, "size")?)? {
            return Err(invalid());
        }
        Ok(Self {
            shape,
            dtype,
            device,
            bytes,
        })
    }

    fn allocate(&self, py: Python<'_>, config: &Config, header: bool) -> PyResult<Py<PyAny>> {
        let torch = py.import("torch")?;
        let device = torch.getattr("device")?;
        let target = if header {
            device.call1(("cpu",))?
        } else if let Some(target) = &config.device {
            device.call1((target,))?
        } else {
            let backend = device
                .call1((&self.device,))?
                .getattr("type")?
                .extract::<String>()?;
            if backend == "cpu" {
                device.call1(("cpu",))?
            } else {
                memory(&backend, config, false)?;
                let index = torch
                    .getattr(backend.as_str())?
                    .call_method0("current_device")?;
                device.call1((backend, index))?
            }
        };
        memory(
            &target.getattr("type")?.extract::<String>()?,
            config,
            header,
        )?;
        let kw = PyDict::new(py);
        kw.set_item("device", target)?;
        kw.set_item("dtype", torch.getattr(self.dtype.as_str())?)?;
        let tensor = torch
            .getattr("empty")?
            .call((PyTuple::new(py, &self.shape)?,), Some(&kw))?;
        if tensor_size(&tensor)? != self.bytes {
            return Err(invalid());
        }
        Ok(tensor.unbind())
    }
}

fn descriptors(data: &Bound<'_, PyDict>, specs: &[Spec]) -> PyResult<Vec<Group>> {
    let mut groups = Vec::new();
    let mut seen = vec![false; specs.len()];
    for value in list(data, "descriptor_groups", specs.len())?.iter() {
        let g = value.cast::<PyDict>()?;
        let memory = field(g, "memory_type")?.extract::<String>()?;
        let indices = list(g, "tensor_indices", specs.len())?;
        let regions = list(g, "regions", specs.len())?;
        if !matches!(memory.as_str(), "DRAM" | "VRAM")
            || indices.is_empty()
            || regions.len() != indices.len()
        {
            return Err(invalid());
        }
        let mut group = Group {
            memory,
            ..Group::default()
        };
        for (index, region) in indices.iter().zip(regions.iter()) {
            let idx = integer(&index)?;
            if idx >= specs.len()
                || seen[idx]
                || !(region.is_instance_of::<PyTuple>() || region.is_instance_of::<PyList>())
                || !matches!(region.len()?, 3 | 4)
            {
                return Err(invalid());
            }
            let addr = integer(&region.get_item(0)?)?;
            let bytes = integer(&region.get_item(1)?)?;
            let dev = integer(&region.get_item(2)?)?;
            if addr == 0
                || addr.checked_add(bytes).is_none()
                || dev > i32::MAX as usize
                || bytes == 0
                || bytes != specs[idx].bytes
            {
                return Err(invalid());
            }
            seen[idx] = true;
            group.indices.push(idx);
            group.regions.push((addr, bytes, dev));
        }
        groups.push(group);
    }
    if specs
        .iter()
        .zip(seen)
        .any(|(s, present)| present != (s.bytes > 0))
    {
        return Err(invalid());
    }
    Ok(groups)
}

pub(super) fn incoming(
    py: Python<'_>,
    config: &Config,
    mut reservation: Reservation,
    data: &Bound<'_, PyDict>,
) -> PyResult<Incoming> {
    if integer(&field(data, "schema_version")?)? != 1 {
        return Err(invalid());
    }
    let format = Format::parse(field(data, "kind")?.extract::<&str>()?)?;
    let specs = list(data, "tensor_specs", MAX_TENSORS)?
        .iter()
        .map(Spec::parse)
        .collect::<PyResult<Vec<_>>>()?;
    let first = specs.first().ok_or_else(invalid)?;
    if format != Format::Tensors
        && (first.dtype != "uint8"
            || first.bytes == 0
            || first.shape.len() != 1
            || first.bytes > codec::MAX_FRAME_BYTES
            || (format == Format::Object) != (specs.len() == 1))
    {
        return Err(invalid());
    }
    let groups = descriptors(data, &specs)?;
    let total = specs
        .iter()
        .try_fold(0usize, |n, s| {
            n.checked_add(s.bytes).filter(|n| *n <= config.max_payload)
        })
        .ok_or_else(invalid)?;
    if let Some(advertised) = data.get_item("size")? {
        if integer(&advertised)? != total {
            return Err(invalid());
        }
    }
    let agent = field(data, "agent_metadata")?.cast_into::<PyBytes>()?;
    if agent.as_bytes().len() > MAX_METADATA || (agent.as_bytes().is_empty() && !groups.is_empty())
    {
        return Err(invalid());
    }
    reservation.shrink(total)?;
    let tensors = specs
        .iter()
        .enumerate()
        .map(|(i, s)| s.allocate(py, config, i == 0 && format != Format::Tensors))
        .collect::<PyResult<Vec<_>>>()?;
    wait_streams(py, &tensors)?;
    let mut reads = Vec::new();
    for group in groups {
        let mut local = Vec::<Read>::new();
        for (idx, remote) in group.indices.into_iter().zip(group.regions) {
            let (kind, region) = local_region(
                tensors[idx].bind(py),
                remote.1,
                config,
                idx == 0 && format != Format::Tensors,
            )?;
            let index = local
                .iter()
                .position(|r| r.local.memory == kind)
                .unwrap_or_else(|| {
                    local.push(Read {
                        local: Group {
                            memory: kind.into(),
                            ..Group::default()
                        },
                        remote_memory: group.memory.clone(),
                        remote: Vec::new(),
                    });
                    local.len() - 1
                });
            local[index].local.regions.push(region);
            local[index].remote.push(remote);
        }
        reads.extend(local);
    }
    Ok(Incoming {
        format,
        buffers: Buffers {
            tensors,
            reservation,
        },
        reads,
        agent: agent.unbind(),
    })
}
