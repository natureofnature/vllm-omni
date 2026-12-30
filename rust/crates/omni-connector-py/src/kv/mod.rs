// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! KV planning and assembly. The topology chooses routes and spans. PyTorch
//! owns the storage, indexing, concatenation and device transfers.

use omni_connector_runtime::kv::{self, HeadSlice, Layout, Topology};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyTuple};

mod packet;
mod session;
mod wire;

use packet::Packet;

pub(crate) const BAGEL_COLLECTOR: &str =
    "vllm_omni.model_executor.stage_input_processors.bagel.collect_cfg_kv_caches";

fn required<'py>(dict: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    dict.get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("missing KV field {key}")))
}

fn shape(item: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    item.getattr("shape")?.extract()
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("KV_TRANSFER_API_VERSION", 1)?;
    module.add("STAGE_TRANSFER_API_VERSION", 1)?;
    module.add_class::<KVPlan>()?;
    module.add_class::<session::StageTransfer>()?;
    module.add_class::<session::KVTransfer>()
}

/// Reusable rank plan. No request or transfer state lives in this object.
#[pyclass(frozen, module = "_omni_shm")]
struct KVPlan(Topology);

#[pymethods]
impl KVPlan {
    #[new]
    fn new(source_tp: usize, target_tp: usize, local_rank: usize) -> PyResult<Self> {
        Ok(Self(
            Topology::new(source_tp, target_tp, local_rank).map_err(PyValueError::new_err)?,
        ))
    }

    fn send_keys(&self, request: &str, source: &str, target: &str) -> PyResult<Vec<String>> {
        Ok(self
            .0
            .send_keys(request, source, target)
            .map_err(PyValueError::new_err)?
            .into_iter()
            .map(|(key, _)| key)
            .collect())
    }

    fn recv_keys(
        &self,
        request: &str,
        source: &str,
        target: &str,
    ) -> PyResult<Vec<(String, Option<usize>)>> {
        self.0
            .recv_keys(request, source, target)
            .map_err(PyValueError::new_err)
    }

    #[staticmethod]
    #[pyo3(signature=(base, stage, rank=0, replica=0))]
    fn port(base: u32, stage: u32, rank: u32, replica: u32) -> PyResult<u16> {
        kv::port(base, stage, rank, replica).map_err(PyValueError::new_err)
    }

    #[staticmethod]
    fn sample_id(request: &str, index: usize) -> String {
        kv::sample_id(request, index)
    }

    #[staticmethod]
    fn encode<'py>(payload: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyBytes>> {
        wire::encode(Packet::read(payload)?)
    }

    #[staticmethod]
    fn encode_tensor<'py>(payload: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        wire::encode_tensor(Packet::read(payload)?)
    }

    #[staticmethod]
    fn decode<'py>(raw: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
        wire::decode(raw)?.into_dict()
    }

    #[staticmethod]
    #[pyo3(signature=(request_id, block_ids, seq_len, caches, block_size, cache_dtype, metadata=None))]
    fn extract<'py>(
        request_id: String,
        block_ids: Vec<i64>,
        seq_len: usize,
        caches: &Bound<'py, PyAny>,
        block_size: usize,
        cache_dtype: &str,
        metadata: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        packet::extract(
            request_id,
            block_ids,
            seq_len,
            caches,
            block_size,
            cache_dtype,
            metadata,
        )?
        .map(Packet::into_dict)
        .transpose()
    }

    fn for_target<'py>(
        &self,
        payload: &Bound<'py, PyAny>,
        target_rank: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        Packet::read(payload)?
            .for_target(self.0, target_rank)?
            .into_dict()
    }

    fn assemble<'py>(&self, payloads: &Bound<'py, PyList>) -> PyResult<Bound<'py, PyDict>> {
        let shards = payloads
            .iter()
            .map(|v| Packet::read(&v))
            .collect::<PyResult<Vec<_>>>()?;
        packet::assemble(self.0, shards)?.into_dict()
    }
}
