// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Python binding for synchronous batch helpers and the threaded SHM runtime.

use omni_connector_shm::transfer::{self, Deadline, Error};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyList};
use std::time::Duration;

type Response<'py> = (&'static str, Option<Bound<'py, PyBytes>>, Option<String>);

fn parse_deadline(value: Option<f64>) -> PyResult<Deadline> {
    value
        .map(|seconds| {
            Duration::try_from_secs_f64(seconds)
                .map_err(|_| PyValueError::new_err("expected finite non-negative time"))
        })
        .transpose()
}

fn response<'py>(py: Python<'py>, result: Result<Option<Vec<u8>>, Error>) -> Response<'py> {
    match result {
        Ok(None) => ("published", None, None),
        Ok(Some(bytes)) => match PyBytes::new_with(py, bytes.len(), |out| {
            out.copy_from_slice(&bytes);
            Ok(())
        }) {
            Ok(data) => ("claimed", Some(data), None),
            Err(error) => ("consumed_error", None, Some(error.to_string())),
        },
        Err(Error::Miss) => ("miss", None, None),
        Err(Error::Expired) => ("expired", None, None),
        Err(Error::Retryable(e)) => ("retryable", None, Some(e.to_string())),
        Err(Error::Permanent(e)) => ("permanent", None, Some(e.to_string())),
        Err(Error::Consumed(e)) => ("consumed_error", None, Some(e.to_string())),
        Err(Error::Unknown(e)) => ("unknown", None, Some(e.to_string())),
    }
}

fn check_batch(items: &Bound<'_, PyList>, callback: &Bound<'_, PyAny>) -> PyResult<()> {
    if items.len() > 64 || !callback.is_callable() {
        return Err(PyValueError::new_err(
            "expected up to 64 items and a callback",
        ));
    }
    Ok(())
}

#[pyfunction]
#[pyo3(signature = (items, callback, start=None))]
fn publish_batch(
    py: Python<'_>,
    items: &Bound<'_, PyList>,
    callback: &Bound<'_, PyAny>,
    start: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    check_batch(items, callback)?;
    // Snapshot and validate all Python inputs before the first publication.
    let batch = items
        .iter()
        .map(|item| {
            let (name, bytes, end): (String, Bound<'_, PyBytes>, Option<f64>) = item.extract()?;
            Ok((name, bytes, parse_deadline(end)?))
        })
        .collect::<PyResult<Vec<_>>>()?;
    for (index, (name, bytes, end)) in batch.into_iter().enumerate() {
        if let Some(begin) = start {
            if !begin.call1((index,))?.extract::<bool>()? {
                continue;
            }
        }
        let payload = bytes.as_bytes();
        let result = py.detach(|| transfer::publish(&name, payload, end));
        let (status, data, detail) = match result {
            Ok(ino) => ("published", None, Some(ino.to_string())),
            Err(error) => response(py, Err(error)),
        };
        callback.call1((index, status, data, detail))?;
    }
    Ok(())
}

#[pyfunction]
fn claim_batch(
    py: Python<'_>,
    items: &Bound<'_, PyList>,
    callback: &Bound<'_, PyAny>,
) -> PyResult<()> {
    check_batch(items, callback)?;
    let batch = items
        .iter()
        .map(|item| {
            let (name, size, end): (String, Option<usize>, Option<f64>) = item.extract()?;
            Ok((name, size, parse_deadline(end)?))
        })
        .collect::<PyResult<Vec<_>>>()?;
    for (index, (name, size, end)) in batch.into_iter().enumerate() {
        let result = py.detach(|| transfer::claim(&name, size, end));
        let (status, data, detail) = response(py, result.map(Some));
        callback.call1((index, status, data, detail))?;
    }
    Ok(())
}

mod codec;
mod endpoint;
mod kv;
mod mooncake;
mod policy;
mod producer;
mod provider;
mod qwen3;
mod receiver;
mod runtime;
mod snapshot;
#[cfg(all(feature = "control-zmq", target_os = "linux"))]
mod xgmi;
#[cfg(all(feature = "control-zmq", not(target_os = "linux")))]
mod xgmi {
    use pyo3::{exceptions::PyRuntimeError, prelude::*};
    pub(crate) fn live() -> bool {
        false
    }
    pub(crate) fn exposed() -> bool {
        false
    }
    pub(crate) fn expose() -> bool {
        false
    }
    pub(crate) fn member(_: u32) -> PyResult<u32> {
        Err(PyRuntimeError::new_err("supervised XGMI requires Linux"))
    }
    pub(crate) fn open(stage: u32, _: &str) -> PyResult<()> {
        member(stage).map(|_| ())
    }
}

#[pymodule]
fn _omni_shm(module: &Bound<'_, PyModule>) -> PyResult<()> {
    #[cfg(all(feature = "control-zmq", target_os = "linux"))]
    module.add_function(wrap_pyfunction!(xgmi::_attest_xgmi, module)?)?;
    provider::register(module)?;
    kv::register(module)?;
    mooncake::register(module)?;
    module.add_function(wrap_pyfunction!(codec::encode_payload, module)?)?;
    module.add_function(wrap_pyfunction!(codec::decode_payload, module)?)?;
    module.add_class::<ShmBackend>()?;
    module.add_class::<runtime::Runtime>()?;
    qwen3::register(module)?;
    policy::register(module)?;
    module.add_class::<receiver::Receiver>()?;
    module.add_class::<endpoint::Endpoint>()?;
    module.add_class::<producer::Producer>()?;
    snapshot::register(module)?;
    module.add_function(wrap_pyfunction!(publish_batch, module)?)?;
    module.add_function(wrap_pyfunction!(claim_batch, module)?)?;
    Ok(())
}

use omni_connector_shm::ShmBackend as Backend;
use std::sync::{Arc, Mutex};

/// Standalone physical endpoint. Stateless batches never construct one.
#[pyclass(frozen)]
struct ShmBackend(Mutex<Option<Arc<Backend>>>);

impl ShmBackend {
    fn backend(&self) -> PyResult<Arc<Backend>> {
        self.0
            .lock()
            .unwrap()
            .clone()
            .ok_or_else(|| PyValueError::new_err("closed SHM backend"))
    }
}

#[pymethods]
impl ShmBackend {
    #[new]
    #[pyo3(signature=(scope, stage, atomic, wakeups=true))]
    fn new(
        py: Python<'_>,
        scope: String,
        stage: u32,
        atomic: bool,
        wakeups: bool,
    ) -> PyResult<Self> {
        let backend = py.detach(|| Backend::new(&scope, stage, atomic, wakeups))?;
        Ok(Self(Mutex::new(Some(Arc::new(backend)))))
    }

    fn name(&self, key: &str) -> PyResult<String> {
        Ok(self.backend()?.name(key))
    }

    fn peer_visible(&self, py: Python<'_>, to_stage: u32) -> PyResult<bool> {
        let backend = self.backend()?;
        Ok(py.detach(|| backend.peer_visible(to_stage)))
    }

    #[pyo3(signature=(to_stage, key, payload, deadline=None))]
    fn publish<'py>(
        &self,
        py: Python<'py>,
        to_stage: u32,
        key: &str,
        payload: &[u8],
        deadline: Option<f64>,
    ) -> PyResult<Response<'py>> {
        let backend = self.backend()?;
        let end = parse_deadline(deadline)?;
        let result = py.detach(|| backend.publish(to_stage, key, payload, end));
        Ok(response(py, result.map(|_| None)))
    }

    #[pyo3(signature=(key, size=None, deadline=None))]
    fn claim<'py>(
        &self,
        py: Python<'py>,
        key: &str,
        size: Option<usize>,
        deadline: Option<f64>,
    ) -> PyResult<Response<'py>> {
        let backend = self.backend()?;
        let end = parse_deadline(deadline)?;
        Ok(response(
            py,
            py.detach(|| backend.claim(key, size, end)).map(Some),
        ))
    }

    fn get_wakeup_generation(&self) -> PyResult<Option<u64>> {
        Ok(self.backend()?.get_wakeup_generation())
    }

    fn wait_for_change(&self, py: Python<'_>, generation: u64, timeout: f64) -> PyResult<bool> {
        let backend = self.backend()?;
        let timeout = Duration::try_from_secs_f64(timeout)
            .map_err(|_| PyValueError::new_err("invalid timeout"))?;
        Ok(py.detach(|| backend.wait_for_change(generation, timeout)))
    }

    fn cleanup(&self, py: Python<'_>, key: &str) -> PyResult<bool> {
        let backend = self.backend()?;
        Ok(py.detach(|| backend.cleanup(key))?)
    }

    fn cleanup_prefix(&self, py: Python<'_>, prefix: &str) -> PyResult<usize> {
        let backend = self.backend()?;
        Ok(py.detach(|| backend.cleanup_prefix(prefix))?)
    }

    #[pyo3(signature=(max_keys=64))]
    fn reap_consumed(&self, py: Python<'_>, max_keys: usize) -> PyResult<usize> {
        let backend = self.backend()?;
        Ok(py.detach(|| backend.reap_consumed(max_keys)))
    }

    fn close(&self, py: Python<'_>) {
        let backend = self.0.lock().unwrap().take();
        if let Some(backend) = backend {
            py.detach(move || backend.interrupt_wait());
        }
    }
}
