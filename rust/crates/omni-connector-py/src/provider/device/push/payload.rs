// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! CPU staging is private. The public buffer owns detached bytes and
//! cannot alias a registration, even if kept after release or close.

use super::super::buffer::{self, owned_bytes, OwnedBuffer};
use crate::codec;
use omni_connector_runtime::control::transfer::{
    Lease, Operation, Request, Transfers, GUARD, PAGE,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyDict};
use sha2::{Digest, Sha256};
use std::sync::Arc;

const LEFT: u8 = 0x69;
const RIGHT: u8 = 0xd3;

pub(super) struct Memory {
    tensor: Py<PyAny>,
    pub base: u64,
    pub port: u16,
}

impl Memory {
    pub fn new(py: Python<'_>, bytes: usize, port: u16) -> PyResult<Arc<Self>> {
        let torch = py.import("torch")?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("dtype", torch.getattr("uint8")?)?;
        kwargs.set_item("device", "cpu")?;
        let storage = torch.call_method("empty", (bytes + PAGE - 1,), Some(&kwargs))?;
        let ptr = storage.call_method0("data_ptr")?.extract::<usize>()?;
        let shift = ptr.wrapping_neg() % PAGE;
        let tensor = storage.call_method1("narrow", (0, shift, bytes))?;
        let base = tensor.call_method0("data_ptr")?.extract::<u64>()?;
        if base == 0
            || !base.is_multiple_of(PAGE as u64)
            || base.checked_add(bytes as u64).is_none()
            || port == 0
        {
            return Err(PyRuntimeError::new_err(
                "invalid native transfer registration",
            ));
        }
        Ok(Arc::new(Self {
            tensor: tensor.unbind(),
            base,
            port,
        }))
    }

    fn slice<'py>(
        &self,
        py: Python<'py>,
        offset: usize,
        size: usize,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.tensor
            .bind(py)
            .call_method1("narrow", (0, offset, size))
    }

    pub fn guard(&self, py: Python<'_>, lease: &Lease) -> PyResult<()> {
        self.slice(py, lease.offset() - GUARD, GUARD)?
            .call_method1("fill_", (LEFT,))?;
        self.slice(py, lease.offset() + lease.size(), GUARD)?
            .call_method1("fill_", (RIGHT,))?;
        Ok(())
    }

    pub fn check_guards(&self, py: Python<'_>, lease: &Lease) -> PyResult<()> {
        for (offset, value) in [
            (lease.offset() - GUARD, LEFT),
            (lease.offset() + lease.size(), RIGHT),
        ] {
            if owned_bytes(&self.slice(py, offset, GUARD)?)?.as_bytes() != [value; GUARD] {
                return Err(PyRuntimeError::new_err(
                    "transfer registration guard changed",
                ));
            }
        }
        Ok(())
    }

    pub fn stage_frame(&self, py: Python<'_>, raw: &[u8], lease: &Lease) -> PyResult<()> {
        if raw.len() != lease.size() {
            return Err(PyValueError::new_err(
                "invalid reserved transfer frame size",
            ));
        }
        let torch = py.import("torch")?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("dtype", torch.getattr("uint8")?)?;
        let tensor =
            torch.call_method("frombuffer", (PyByteArray::new(py, raw),), Some(&kwargs))?;
        self.guard(py, lease)?;
        self.slice(py, lease.offset(), lease.size())?
            .call_method1("copy_", (tensor, false))?;
        Ok(())
    }

    pub fn stage(
        &self,
        py: Python<'_>,
        transfers: &Transfers,
        data: &Bound<'_, PyAny>,
    ) -> PyResult<Option<(Arc<Lease>, bool)>> {
        let Some((value, size, raw)) = buffer::source(py, data)? else {
            return Ok(None);
        };
        let lease = match transfers.allocate(size) {
            Ok(v) => v,
            Err(err)
                if matches!(
                    err.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::InvalidInput
                ) =>
            {
                return Ok(None)
            }
            Err(err) => return Err(err.into()),
        };
        let bytes = buffer::view(py, &value, size)?;
        self.guard(py, &lease)?;
        // Synchronous copy on the caller's current stream, before publication.
        self.slice(py, lease.offset(), size)?
            .call_method1("copy_", (bytes, false))?;
        Ok(Some((lease, raw)))
    }

    pub fn snapshot<'py>(
        &self,
        py: Python<'py>,
        op: &Operation,
        lease: &Lease,
    ) -> PyResult<(Bound<'py, PyBytes>, [u8; 32])> {
        let owned = owned_bytes(&self.slice(py, lease.offset(), lease.size())?)?;
        self.check_guards(py, lease)?;
        let bytes = owned.as_bytes();
        if bytes.len() != op.offer.size {
            return Err(PyRuntimeError::new_err("transfer snapshot length changed"));
        }
        let binding = op.request(Request::Pull)?;
        let digest: [u8; 32] = py.detach(|| {
            Sha256::new()
                .chain_update(&binding)
                .chain_update(bytes)
                .finalize()
                .into()
        });
        Ok((owned, digest))
    }

    pub fn read(
        py: Python<'_>,
        verified: &Bound<'_, PyBytes>,
        raw: bool,
        managed: bool,
    ) -> PyResult<Py<PyAny>> {
        let snapshot = verified.as_bytes();
        if !raw {
            return codec::decode(py, snapshot);
        }
        let torch = py.import("torch")?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("dtype", torch.getattr("uint8")?)?;
        let mut tensor = torch.call_method(
            "frombuffer",
            (PyByteArray::new(py, snapshot),),
            Some(&kwargs),
        )?;
        if !tensor
            .call_method0("data_ptr")?
            .extract::<usize>()?
            .is_multiple_of(16)
        {
            tensor = tensor.call_method0("clone")?;
        }
        let bytes = tensor.unbind();
        if managed {
            Ok(Py::new(
                py,
                OwnedBuffer {
                    bytes: Some(bytes),
                    size: snapshot.len(),
                },
            )?
            .into_any())
        } else {
            Ok(bytes)
        }
    }
}
