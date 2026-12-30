// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Validate the actual tensor before handing any address to the SDK.
//! Copies use the selected accelerator's current stream.
use super::{
    super::buffer::{self, OwnedBuffer},
    config::Config,
};
use omni_connector_runtime::control::transfer::{Lease, GUARD, PAGE};
use pyo3::{
    exceptions::PyRuntimeError,
    prelude::*,
    types::{PyBytes, PyDict},
};
use sha2::{Digest, Sha256};

const LEFT: u8 = 0x3c;
const RIGHT: u8 = 0xa9;

pub(super) struct Memory {
    pub tensor: Py<PyAny>,
    pub base: usize,
    pub(super) bytes: usize,
    kind: &'static str,
    device: usize,
}

fn invalid() -> PyErr {
    PyRuntimeError::new_err("native READ device registration or guard mismatch")
}

impl Memory {
    pub fn allocate(py: Python<'_>, cfg: &Config) -> PyResult<Self> {
        let torch = py.import("torch")?;
        let kind = cfg.torch_device();
        let args = PyDict::new(py);
        args.set_item("dtype", torch.getattr("uint8")?)?;
        args.set_item("device", format!("{kind}:{}", cfg.device))?;
        let xgmi = cfg.xgmi_hip.as_deref();
        let capacity = if xgmi.is_some() {
            cfg.size
        } else {
            cfg.size + PAGE - 1
        };
        let storage = torch.call_method("empty", (capacity,), Some(&args))?;
        let address = storage.call_method0("data_ptr")?.extract::<usize>()?;
        let shift = address.wrapping_neg() % PAGE;
        let tensor = if xgmi.is_some() {
            storage
        } else {
            storage.call_method1("narrow", (0, shift, cfg.size))?
        };
        let device = tensor.getattr("device")?;
        let base = tensor.call_method0("data_ptr")?.extract::<usize>()?;
        if device.getattr("type")?.extract::<&str>()? != kind
            || device.getattr("index")?.extract::<usize>()? != cfg.device
            || !tensor.call_method0("is_contiguous")?.is_truthy()?
            || tensor.getattr("nbytes")?.extract::<usize>()? != cfg.size
            || !tensor.getattr("dtype")?.eq(torch.getattr("uint8")?)?
            || base == 0
            || !base.is_multiple_of(PAGE)
            || base.checked_add(cfg.size).is_none()
            || address.checked_add(shift) != Some(base)
        {
            return Err(invalid());
        }
        if let Some(hash) = xgmi {
            super::xgmi::allocation(py, cfg, &tensor, base, hash)?;
            tensor.call_method0("zero_")?;
        }
        let arena = Self {
            tensor: tensor.unbind(),
            base,
            bytes: cfg.size,
            kind,
            device: cfg.device,
        };
        if xgmi.is_some() {
            arena.sync(py)?;
        }
        Ok(arena)
    }

    pub fn sync(&self, py: Python<'_>) -> PyResult<()> {
        py.import("torch")?
            .getattr(self.kind)?
            .call_method1("current_stream", (self.device,))?
            .call_method0("synchronize")?;
        Ok(())
    }
    fn region<'py>(&self, py: Python<'py>, begin: usize, n: usize) -> PyResult<Bound<'py, PyAny>> {
        if n == 0 || begin.checked_add(n).is_none_or(|end| end > self.bytes) {
            return Err(invalid());
        }
        self.tensor.bind(py).call_method1("narrow", (0, begin, n))
    }

    fn guards(&self, lease: &Lease) -> PyResult<[(usize, u8); 2]> {
        Ok([
            (lease.offset().checked_sub(GUARD).ok_or_else(invalid)?, LEFT),
            (
                lease
                    .offset()
                    .checked_add(lease.size())
                    .ok_or_else(invalid)?,
                RIGHT,
            ),
        ])
    }

    pub fn guard(&self, py: Python<'_>, lease: &Lease) -> PyResult<()> {
        for (start, value) in self.guards(lease)? {
            self.region(py, start, GUARD)?
                .call_method1("fill_", (value,))?;
        }
        self.sync(py)
    }

    fn snapshot<'py>(
        &self,
        py: Python<'py>,
        lease: &Lease,
        tensor: &Bound<'py, PyAny>,
    ) -> PyResult<(Bound<'py, PyBytes>, [u8; 32])> {
        self.sync(py)?;
        for (start, value) in self.guards(lease)? {
            let guard = self.region(py, start, GUARD)?.call_method0("cpu")?;
            if buffer::owned_bytes(&guard)?.as_bytes() != [value; GUARD] {
                return Err(invalid());
            }
        }
        let data = buffer::owned_bytes(&tensor.call_method0("cpu")?)?;
        let raw = data.as_bytes();
        if raw.len() != lease.size() {
            return Err(invalid());
        }
        let digest = py.detach(|| Sha256::digest(raw).into());
        Ok((data, digest))
    }

    pub fn stage(
        &self,
        py: Python<'_>,
        lease: &Lease,
        input: &Bound<'_, PyAny>,
    ) -> PyResult<[u8; 32]> {
        self.guard(py, lease)?;
        let target = self.region(py, lease.offset(), lease.size())?;
        target.call_method1("copy_", (input, false))?;
        self.snapshot(py, lease, &target).map(|(_, digest)| digest)
    }

    pub fn verified(
        &self,
        py: Python<'_>,
        lease: &Lease,
        expected: &[u8; 32],
        raw: bool,
        managed: bool,
    ) -> PyResult<Py<PyAny>> {
        let slab = self.region(py, lease.offset(), lease.size())?;
        // Even for managed raw reads the public buffer owns a distinct
        // device allocation before the registration is reused.
        let value = if raw {
            slab.call_method0("clone")?
        } else {
            slab
        };
        let (bytes, digest) = self.snapshot(py, lease, &value)?;
        if digest != *expected {
            return Err(PyRuntimeError::new_err(
                "native READ payload digest mismatch",
            ));
        }
        if !raw {
            return Ok(bytes.unbind().into_any());
        }
        if managed {
            return Ok(Py::new(
                py,
                OwnedBuffer {
                    bytes: Some(value.unbind()),
                    size: lease.size(),
                },
            )?
            .into_any());
        }
        Ok(value.unbind())
    }
}
