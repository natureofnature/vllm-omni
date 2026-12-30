// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Request-level AR handoffs have no frame producer, receiver or ordered
//! endpoint. They require a registered engine transform at both ends.
use super::*;
use graph::Node;
use sha2::{Digest, Sha256};

#[derive(FromPyObject, serde::Serialize)]
#[pyo3(from_item_all)]
struct Options {
    tp: usize,
    width: usize,
    collector: Option<String>,
    send: bool,
    receive: bool,
    per_sample: bool,
    payload: bool,
}

#[derive(PartialEq, Eq, Hash)]
#[pyclass(frozen, get_all, eq, hash, module = "_omni_shm")]
pub(in crate::policy) struct RequestEdge {
    source: String,
    target: String,
    processor: String,
    source_tp: usize,
    target_tp: usize,
    signature: String,
}

fn invalid() -> PyErr {
    PyValueError::new_err("unsupported rust_full request edge, cache ownership or processor")
}

#[pymethods]
impl RequestEdge {
    #[getter]
    fn image_priors(&self) -> bool {
        self.processor == GLM.path
    }

    fn new_image_priors(&self) -> PyResult<diffusion::inputs::glm::images::GlmImagePriors> {
        if !self.image_priors() {
            return Err(invalid());
        }
        Ok(Default::default())
    }

    fn snapshot_prompt<'py>(&self, original: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        if !self.image_priors() {
            return Err(invalid());
        }
        diffusion::inputs::glm::snapshot(original)
            .map_err(|e| PyValueError::new_err(format!("invalid GLM image source: {e}")))
    }

    fn resume_prompt<'py>(
        &self,
        raw: &Bound<'py, PyDict>,
        original: &Bound<'py, PyAny>,
        sampling: &Bound<'py, PyAny>,
        record: &Bound<'py, pyo3::types::PyBytes>,
    ) -> PyResult<Bound<'py, PyDict>> {
        if !self.image_priors() {
            return Err(invalid());
        }
        diffusion::inputs::glm::record::resume(raw, original, sampling, record)
    }

    /// Adapt the registered hook's result to the installed consumer.
    /// The raw hook has a separate, Python-compatible public contract.
    #[pyo3(signature=(prompt,original,wire,sampling,request=None))]
    fn prepare_prompt(
        &self,
        prompt: &Bound<'_, PyDict>,
        original: &Bound<'_, PyAny>,
        wire: &str,
        sampling: &Bound<'_, PyAny>,
        request: Option<&str>,
    ) -> PyResult<Option<Py<pyo3::types::PyBytes>>> {
        if self.image_priors() {
            diffusion::inputs::glm::attach_image(prompt, original, wire)?;
            diffusion::inputs::glm::images::validate(prompt, sampling)?;
            if let Some(request) = request {
                return Ok(Some(
                    diffusion::inputs::glm::record::seal(prompt, request, wire)?.unbind(),
                ));
            }
        }
        Ok(None)
    }

    #[staticmethod]
    fn resolve(graph: &Bound<'_, PyList>) -> PyResult<Option<Self>> {
        if graph.len() != 2 {
            return Ok(None);
        }
        let a = graph.get_item(0)?;
        let b = graph.get_item(1)?;
        let path = b.get_item("input")?.extract::<Option<String>>()?;
        let collector = b.get_item("collector")?.extract::<Option<String>>()?;
        let prompt = EDGES.iter().find(|edge| {
            edge.context() == Some(Context::Diffusion)
                && edge
                    .input()
                    .is_some_and(|hook| Some(hook.path) == path.as_deref())
        });
        if prompt.is_none() && collector.is_none() {
            return Ok(None);
        }
        let source = a.extract::<Node>()?;
        let target = b.extract::<Node>()?;
        let left = a.extract::<Options>()?;
        let right = b.extract::<Options>()?;
        if source.stage != 0
            || target.stage != 1
            || !source.downstream
            || target.downstream
            || !source.sources.is_empty()
            || target.sources != [0]
            || !source.multimodal
            || source.input.is_some()
            || source.processor.is_some()
            || target.processor.is_some()
            || source.session != "turn"
            || target.session != "turn"
            || source.async_chunk
            || target.async_chunk
            || source.full
            || target.full
            || left.collector.is_some()
            || left.receive
            || right.send
            || right.per_sample
            || left.payload
            || right.payload
            || left.tp == 0
            || right.tp == 0
            || left.width != left.tp
            || right.width != right.tp
        {
            return Err(invalid());
        }
        let edge = prompt.ok_or_else(invalid)?;
        if collector.is_some()
            || !target.accepts(&source, edge)
            || left.send
            || right.receive
            || left.per_sample
            || matches!(path.as_deref(),Some(v) if v==ALPAMAYO.path || v==HUNYUAN.path)
        {
            return Err(invalid());
        }
        let encoded =
            serde_json::to_vec(&(&source, &left, &target, &right)).map_err(|_| invalid())?;
        Ok(Some(Self {
            source: source.model_stage,
            target: target.model_stage,
            processor: path.ok_or_else(invalid)?,
            source_tp: left.tp,
            target_tp: right.tp,
            signature: format!("{:x}", Sha256::digest(encoded)),
        }))
    }
}
