// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Read the vLLM runner ABI while attached. Commands carry owned references
//! and native metadata, never live pointers into a scheduler's request list.

use super::*;
use omni_connector_runtime::producer::StopRules;
use pyo3::types::{PyBool, PyInt};
use std::collections::HashSet;

fn ids(obj: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
    if obj.is_none() {
        return Ok(Vec::new());
    }
    obj.try_iter()?.map(|item| item?.extract()).collect()
}

fn tag<'py>(tags: &Bound<'py, PyAny>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    if let Ok(dict) = tags.cast::<PyDict>() {
        return dict.call_method1("get", (key,));
    }
    let entries = attr(tags, "entries")?;
    if let Ok(dict) = entries.cast::<PyDict>() {
        if let Some(entry) = dict.get_item(key)? {
            return attr(&entry, "scalar_data");
        }
    }
    Ok(tags.py().None().into_bound(tags.py()))
}

#[derive(Default)]
pub(super) struct Request {
    pub prompt: Vec<i64>,
    pub info: Option<Py<PyAny>>,
    pub buffer: Option<Py<PyAny>>,
    pub finish_on_next_stop: bool,
    pub params: Option<Py<PyAny>>,
    pub stop: StopRules,
    pub computed: usize,
    pub resumable: bool,
    pub generation: Option<i64>,
    pub client: usize,
    pub omit: bool,
    pub return_data: bool,
}

impl Request {
    pub(super) fn read(input: &Bound<'_, PyAny>, stage: u32) -> PyResult<Self> {
        let info = attr(input, "additional_information")?;
        let buffer = attr(input, "model_intermediate_buffer")?;
        let last = tag(&info, "omni_final_stage_id")?;
        let return_data = tag(&info, "omni_return_stage_payload")?.is_truthy()?;
        let omit = !return_data
            && last.is_instance_of::<PyInt>()
            && !last.is_instance_of::<PyBool>()
            && last.le(stage)?;
        let params = attr(input, "sampling_params")?;
        let mut stop = StopRules::default();
        if !params.is_none() {
            stop.ids.extend(ids(&attr(&params, "stop_token_ids")?)?);
            if !attr(&params, "ignore_eos")?.is_truthy()? {
                stop.ids
                    .extend(ids(&attr(&params, "_all_stop_token_ids")?)?);
            }
            stop.minimum = attr(&params, "min_tokens")?
                .extract::<Option<usize>>()?
                .unwrap_or_default();
            stop.maximum = attr(&params, "max_tokens")?.extract()?;
        }
        Ok(Self {
            prompt: ids(&attr(input, "prompt_token_ids")?)?,
            info: (!info.is_none()).then(|| info.unbind()),
            buffer: (!buffer.is_none()).then(|| buffer.unbind()),
            finish_on_next_stop: attr(input, "_joyai_finish_on_next_stop")?.is_truthy()?,
            params: (!params.is_none()).then(|| params.unbind()),
            stop,
            computed: attr(input, "num_computed_tokens")?
                .extract::<Option<usize>>()?
                .unwrap_or_default(),
            resumable: attr(input, "resumable")?.is_truthy()?,
            generation: attr(input, "segment_generation")?.extract()?,
            client: attr(input, "client_index")?
                .extract::<Option<usize>>()?
                .unwrap_or_default(),
            omit,
            return_data,
        })
    }
}

pub(super) struct Commit {
    pub tokens: Vec<i64>,
    pub discard: bool,
    pub segment_finished: bool,
    pub finished: bool,
}

impl Commit {
    pub(super) fn read(commit: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            tokens: ids(&commit.getattr("token_ids")?)?,
            discard: attr(commit, "discard")?.is_truthy()?,
            segment_finished: attr(commit, "segment_finished")?.is_truthy()?,
            finished: attr(commit, "request_finished")?.is_truthy()?,
        })
    }
}

#[derive(Default)]
pub(super) struct Frame {
    pub output: Option<Py<PyAny>>,
    pub sampled: Vec<i64>,
    pub perf: Option<(i64, i64)>,
    pub range: Option<(i64, i64)>,
    pub cached: HashSet<String>,
}

fn item<'py>(obj: &Bound<'py, PyAny>, req: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
    if obj.is_none() {
        return Ok(None);
    }
    Ok(obj
        .cast::<PyDict>()?
        .get_item(req)?
        .filter(|v| !v.is_none()))
}

pub(super) struct Batch {
    pub frames: Vec<Frame>,
    pub tagged: bool,
    pub materialized: u64,
    pub deadline: Option<Duration>,
}

impl Batch {
    pub fn extract(
        output: &Bound<'_, PyAny>,
        requests: &[String],
        streaming: bool,
    ) -> PyResult<Self> {
        let payloads = attr(output, "inter_stage_outputs")?;
        let samples = attr(output, "sampled_token_ids")?;
        let materialized = attr(output, "sampled_token_ids_materialized")?;
        if !samples.is_none() && !materialized.is_none() && !materialized.is_truthy()? {
            return Err(PyRuntimeError::new_err(
                "MRv2 native data plane received non-materialized sampled_token_ids",
            ));
        }
        let perf = attr(output, "_duplex_perf_chunks")?;
        let mut frames = Vec::with_capacity(requests.len());
        let payload_count = if payloads.is_none() {
            0
        } else {
            payloads.len()?
        };
        let sample_count = if samples.is_none() { 0 } else { samples.len()? };
        let ranges = (!streaming)
            .then(|| attr(output, "full_payload_token_ranges"))
            .transpose()?;
        let keys = (!streaming)
            .then(|| attr(output, "full_payload_prefix_cache_keys"))
            .transpose()?;
        for (i, req) in requests.iter().enumerate() {
            let mut frame = Frame::default();
            if i < payload_count {
                let data = payloads.get_item(i)?;
                if !data.is_none() {
                    frame.output = Some(data.unbind());
                }
            }
            if i < sample_count {
                frame.sampled = ids(&samples.get_item(i)?)?;
            }
            frame.perf = item(&perf, req)?.map(|v| v.extract()).transpose()?;
            if let Some(ranges) = &ranges {
                frame.range = item(ranges, req)?.map(|v| v.extract()).transpose()?;
            }
            if let Some(keys) = &keys {
                if let Some(values) = item(keys, req)? {
                    frame.cached = values.extract()?;
                }
            }
            frames.push(frame);
        }
        Ok(Self {
            frames,
            tagged: perf.is_truthy()?,
            materialized: 0,
            deadline: None,
        })
    }
}

/// Drop aliases only after the queue owns references to all transported rows.
/// Qwen3-Omni's full hook keeps its independent multimodal result.
pub(super) fn clear_aliases(
    output: &Bound<'_, PyAny>,
    can_send: bool,
    suppress_client: bool,
) -> PyResult<()> {
    let data = attr(output, "inter_stage_outputs")?;
    if can_send && !data.is_none() && attr(output, "pooler_output")?.is(&data) {
        output.setattr("pooler_output", output.py().None())?;
        if suppress_client {
            output.setattr("multimodal_outputs", output.py().None())?;
        }
    }
    output.setattr("inter_stage_outputs", output.py().None())
}
