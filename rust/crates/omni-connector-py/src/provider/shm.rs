// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use super::{permanent, Get, Put};
use crate::codec;
use omni_connector_shm::{
    transfer::{Deadline, Error},
    ShmBackend,
};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict};
use std::io::ErrorKind;

pub(super) fn publish(
    py: Python<'_>,
    backend: &ShmBackend,
    to: &str,
    key: &str,
    bytes: &[u8],
) -> PyResult<Put> {
    let name = backend.checked_name(key).map_err(|e| permanent(py, e))?;
    // Prepare the receipt before the publication point. A post-link
    // allocation failure must never tell the caller to retry a sent item.
    let handle = PyDict::new(py);
    handle.set_item("name", name)?;
    handle.set_item("size", bytes.len())?;
    let receipt = PyDict::new(py);
    receipt.set_item("shm", handle)?;
    receipt.set_item("size", bytes.len())?;
    let stage = to.parse().ok();
    match py.detach(|| backend.publish_to(stage, key, bytes, None, None, || {})) {
        Ok(()) => Ok((true, bytes.len(), Some(receipt.unbind()))),
        Err(Error::Expired | Error::Miss | Error::Retryable(_)) => Ok((false, 0, None)),
        Err(Error::Permanent(e))
            if matches!(
                e.kind(),
                ErrorKind::AlreadyExists | ErrorKind::NotConnected | ErrorKind::NotFound
            ) =>
        {
            Ok((false, 0, None))
        }
        Err(Error::Permanent(e) | Error::Consumed(e) | Error::Unknown(e)) => Err(permanent(py, e)),
    }
}

fn size(py: Python<'_>, data: &Bound<'_, PyDict>) -> PyResult<Option<usize>> {
    let Some(value) = data.get_item("size")? else {
        return Ok(None);
    };
    let size = value
        .extract::<usize>()
        .ok()
        .filter(|n| *n > 0 && *n <= codec::MAX_FRAME_BYTES);
    if value.is_instance_of::<PyBool>() || size.is_none() {
        return Err(permanent(py, "invalid SHM handle size"));
    }
    Ok(size)
}

fn validate_handle(
    py: Python<'_>,
    key: &str,
    name: &str,
    metadata: Option<&Bound<'_, PyDict>>,
) -> PyResult<Option<usize>> {
    let Some(metadata) = metadata else {
        return Ok(None);
    };
    // A logical key may itself be "shm" or "size". An outer "shm"
    // containing another receipt denotes a key-indexed envelope, even
    // when the requested key is a different member of that envelope.
    let direct = if let Some(raw) = metadata.get_item("shm")? {
        let handle = raw
            .cast::<PyDict>()
            .map_err(|_| permanent(py, "invalid SHM handle"))?;
        handle.contains("name")? || !handle.contains("shm")?
    } else {
        false
    };
    let keyed = if direct {
        None
    } else {
        metadata.get_item(key)?
    };
    let envelope = if let Some(value) = keyed.as_ref() {
        value
            .cast::<PyDict>()
            .map_err(|_| permanent(py, "invalid keyed SHM metadata"))?
    } else {
        metadata
    };
    let Some(handle) = envelope.get_item("shm")? else {
        return Ok(None);
    };
    let handle = handle
        .cast::<PyDict>()
        .map_err(|_| permanent(py, "invalid SHM handle"))?;
    if !handle
        .get_item("name")?
        .is_some_and(|v| v.extract::<&str>().is_ok_and(|n| n == name))
    {
        return Err(permanent(
            py,
            "SHM handle does not match key in this deployment",
        ));
    }
    let inner = size(py, handle)?;
    let outer = size(py, envelope)?;
    if inner.zip(outer).is_some_and(|(a, b)| a != b) {
        return Err(permanent(py, "conflicting SHM metadata sizes"));
    }
    Ok(inner.or(outer))
}

pub(super) fn claim(
    py: Python<'_>,
    backend: &ShmBackend,
    key: &str,
    metadata: Option<&Bound<'_, PyDict>>,
    deadline: Deadline,
    lease: Option<&std::sync::Arc<super::ReadLease>>,
) -> PyResult<Get> {
    let name = backend.checked_name(key).map_err(|e| permanent(py, e))?;
    let expected = validate_handle(py, key, &name, metadata)?;
    let bytes = match py.detach(|| {
        let mut grant = None;
        let result =
            backend.claim_limited_if(key, expected, deadline, codec::MAX_FRAME_BYTES, || {
                if let Some(lease) = lease {
                    grant = Some(lease.grant()?);
                }
                Some(())
            });
        if matches!(result, Err(Error::Miss | Error::Retryable(_))) {
            if let Some(grant) = grant {
                grant.miss();
            }
        }
        result
    }) {
        Ok(data) => data,
        Err(Error::Miss | Error::Expired | Error::Retryable(_)) => return Ok(None),
        Err(Error::Permanent(e) | Error::Unknown(e) | Error::Consumed(e)) => {
            return Err(permanent(py, e))
        }
    };
    let object = codec::decode(py, &bytes).map_err(|cause| {
        let error = permanent(py, format!("failed to decode claimed SHM payload: {cause}"));
        error.set_cause(py, Some(cause));
        error
    })?;
    Ok(Some((object, bytes.len())))
}
