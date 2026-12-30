// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Request-level AR handoffs have no frame producer, receiver or ordered
//! endpoint. A KV prefix, when required, follows its own rank mapping.
use super::*;
use crate::kv::BAGEL_COLLECTOR;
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
pub(crate) struct RequestEdge {
    pub(crate) source: String,
    pub(crate) target: String,
    pub(crate) processor: Option<String>,
    pub(crate) collector: Option<String>,
    pub(crate) cache: bool,
    pub(crate) per_sample: bool,
    pub(crate) source_tp: usize,
    pub(crate) target_tp: usize,
    pub(crate) signature: String,
}

fn invalid() -> PyErr {
    PyValueError::new_err("unsupported rust_full request edge, cache ownership or processor")
}

#[pymethods]
impl RequestEdge {
    #[getter]
    fn image_priors(&self) -> bool {
        self.processor.as_deref() == Some(GLM.path)
    }

    #[getter]
    pub(crate) fn store_cache(&self) -> bool {
        self.cache
            && self.source_tp == 1
            && self.target_tp == 1
            && (self.processor.as_deref() == Some(ALPAMAYO.path)
                || self.collector.as_deref() == Some(BAGEL_COLLECTOR))
    }

    #[getter]
    pub(crate) fn hunyuan_tp2(&self) -> bool {
        self.processor.as_deref() == Some(HUNYUAN.path)
            && self.cache
            && self.source_tp == 2
            && self.target_tp == 2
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
        let (cache, per_sample) = if let Some(edge) = prompt {
            if collector.is_some() || !target.accepts(&source, edge) {
                return Err(invalid());
            }
            let per_sample = path.as_deref() == Some(ALPAMAYO.path);
            (
                per_sample || path.as_deref() == Some(HUNYUAN.path),
                per_sample,
            )
        } else {
            if collector.as_deref() != Some(BAGEL_COLLECTOR)
                || path.is_some()
                || target.multimodal
                || (source.model_stage.as_str(), source.worker_type.as_str()) != THINKER
                || (target.model_stage.as_str(), target.worker_type.as_str()) != DIT
            {
                return Err(invalid());
            }
            (true, false)
        };
        if cache != left.send || cache != right.receive || per_sample != left.per_sample {
            return Err(invalid());
        }
        let encoded =
            serde_json::to_vec(&(&source, &left, &target, &right)).map_err(|_| invalid())?;
        Ok(Some(Self {
            source: source.model_stage,
            target: target.model_stage,
            processor: path,
            collector,
            cache,
            per_sample,
            source_tp: left.tp,
            target_tp: right.tp,
            signature: format!("{:x}", Sha256::digest(encoded)),
        }))
    }
}
