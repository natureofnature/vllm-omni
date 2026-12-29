// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! GLM-TTS regenerates cumulative speech codes and crops the stable prefix.
//! The DiT caches its diffusion history, so preserve the original schedule
//! and the actual block sizes separately, and send conditioning only once.

use super::*;
use pyo3::types::PyFloat;

const VOICE: &[(&str, &str)] = &[
    ("prompt_speech_token", "speech_token"),
    ("prompt_feat", "speech_feat"),
    ("embedding", "embedding"),
];

fn read<'py>(
    data: &Bound<'py, PyAny>,
    name: &str,
    serialized: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let get_field = |name: &str| {
        if serialized {
            additional(data, name)
        } else {
            get(data, name)
        }
    };
    let value = get_field(name)?;
    if name == "prompt_speech_token" && value.is_none() {
        get_field("prompt_token")
    } else {
        Ok(value)
    }
}

fn clone_tensor<'py>(
    torch: Torch<'_, 'py>,
    value: Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let value = if value.is_instance_of::<PyList>() && !value.is_empty()? {
        value.get_item(0)?
    } else {
        value
    };
    if !torch.is_tensor(&value)? {
        return Ok(None);
    }
    Ok(Some(cpu(&value)?.call_method0("clone")?))
}

fn reference<'py>(torch: Torch<'_, 'py>, step: &Step<'_, 'py>) -> PyResult<Option<Py<PyDict>>> {
    let info = attr(step.request, "additional_information")?;
    let voice = PyDict::new(step.request.py());
    for &(source, target) in VOICE {
        let mut value = clone_tensor(torch, read(&info, source, true)?)?;
        if value.is_none() && step.output.is_instance_of::<PyDict>() {
            value = clone_tensor(torch, read(step.output, source, false)?)?;
        }
        if let Some(tensor) = value {
            voice.set_item(target, tensor)?;
        }
    }
    Ok((!voice.is_empty()).then(|| voice.unbind()))
}

fn private<'py>(
    py: Python<'py>,
    history: &[usize],
    pattern: &[usize],
    crossfade: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let data = PyDict::new(py);
    data.set_item("chunk_sizes_history", history)?;
    data.set_item("block_pattern", pattern)?;
    if let Some(seconds) = crossfade {
        data.set_item("crossfade_sec", seconds)?;
    }
    let kv = PyDict::new(py);
    kv.set_item("glm_tts", data)?;
    Ok(kv)
}

struct Prompt;

pub(in crate::policy) fn glm_input() -> Box<dyn InputTransform> {
    Box::new(Prompt)
}

impl InputTransform for Prompt {
    fn transform<'py>(
        &mut self,
        sources: &Bound<'py, PyAny>,
        _: Option<&Bound<'py, PyAny>>,
        _: bool,
        _: Option<usize>,
    ) -> PyResult<Bound<'py, PyList>> {
        let py = sources.py();
        let module = py.import("torch")?;
        let torch = Torch(&module);
        let result = PyList::empty(py);
        for item in sources.try_iter()? {
            let source = item?;
            let id = source.getattr("request_id")?;
            let data = source
                .getattr("outputs")?
                .get_item(0)?
                .getattr("multimodal_output")?;
            let speech = data.call_method1("get", ("speech_tokens",))?;
            let ids = PyList::empty(py);
            if torch.is_tensor(&speech)? {
                let values = tokens(&cpu(&speech)?.call_method0("long")?)?;
                for id in values.into_iter().filter(|v| *v >= 0) {
                    ids.append(id)?;
                }
            } else if !speech.is_none() {
                for token in speech.try_iter()? {
                    let token = token?;
                    if token.ge(0)? {
                        ids.append(token)?;
                    }
                }
            }
            let info = PyDict::new(py);
            info.set_item("speech_tokens", &ids)?;
            let embed = PyDict::new(py);
            let mut has_voice = false;
            for &(source, target) in VOICE {
                let value = read(&data, source, false)?;
                has_voice |= !value.is_none();
                embed.set_item(target, value)?;
            }
            if has_voice {
                info.set_item("embed", embed)?;
            }
            let meta = PyDict::new(py);
            meta.set_item("req_id", [&id])?;
            meta.set_item("left_context_size", 0)?;
            meta.set_item("stream_finished", true)?;
            info.set_item("meta", meta)?;
            let sizes = [ids.len().max(1)];
            info.set_item("kv_metadata", private(py, &sizes, &sizes, None)?)?;
            let prompt = PyDict::new(py);
            if ids.is_empty() {
                let _ = log(
                    py,
                    "warning",
                    &format!("No valid speech tokens for request {id}"),
                );
                prompt.set_item("prompt_token_ids", [0])?;
            } else {
                prompt.set_item("prompt_token_ids", ids)?;
            }
            prompt.set_item("additional_information", info)?;
            result.append(prompt)?;
        }
        Ok(result)
    }
}

struct State {
    tokens: Vec<i64>,
    history: Vec<usize>,
    sent: usize,
    closed: bool,
    voice: Option<Py<PyDict>>,
}

struct Stream {
    torch: Py<PyModule>,
    pattern: Vec<usize>,
    crossfade: f64,
    requests: HashMap<String, State>,
}

pub(in crate::policy) fn glm_stream(
    _: &str,
    config: Config<'_, '_>,
) -> PyResult<Box<dyn StagePolicy>> {
    let py = config.model.py();
    let pattern = match config.extra.get_item("codec_chunk_frames")? {
        None => vec![25],
        Some(list) if list.is_instance_of::<PyList>() => list
            .try_iter()?
            .map(|v| integer(&v?))
            .collect::<PyResult<Vec<_>>>()?,
        Some(value) => vec![integer(&value)?],
    };
    setting(config.extra, "codec_left_context_frames", 25)?;
    let crossfade = match config.extra.get_item("crossfade_sec")? {
        None => 0.1,
        Some(value) => py.get_type::<PyFloat>().call1((value,))?.extract::<f64>()?,
    };
    if pattern.is_empty() || pattern.contains(&0) || !crossfade.is_finite() {
        return Err(PyValueError::new_err("invalid GLM-TTS streaming schedule"));
    }
    Ok(Box::new(Stream {
        torch: py.import("torch")?.unbind(),
        pattern,
        crossfade,
        requests: HashMap::new(),
    }))
}

impl StagePolicy for Stream {
    fn allows_segments(&self) -> bool {
        false
    }
    fn clear(&mut self, stream: &str) {
        self.requests.remove(stream);
    }

    fn build<'py>(&mut self, step: Step<'_, 'py>) -> PyResult<Payload<'py>> {
        let py = step.request.py();
        let torch = Torch(self.torch.bind(py));
        let mut id = attr(step.request, "external_req_id")?;
        if !id.is_truthy()? {
            id = attr(step.request, "request_id")?;
        }
        if id.is_none() {
            return Err(PyValueError::new_err(
                "GLM-TTS request is missing request id",
            ));
        }
        let stream = id.extract::<String>()?;
        let last = finished(&step)?;
        let state = match self.requests.entry(stream.clone()) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) => entry.insert(State {
                tokens: Vec::new(),
                sent: 0,
                closed: false,
                history: Vec::new(),
                voice: reference(torch, &step)?,
            }),
        };
        if state.closed {
            return Ok(None);
        }
        let mut current = None;
        if step.output.is_instance_of::<PyDict>() {
            let speech = get(step.output, "speech_tokens")?;
            if torch.is_tensor(&speech)? && numel(&speech)? > 0 {
                let token = speech
                    .call_method1("reshape", (-1,))?
                    .get_item(-1)?
                    .call_method0("long")?
                    .call_method0("item")?
                    .extract::<i64>()?;
                if token >= 0 {
                    current = Some(token);
                }
            }
        } else if !last {
            return Ok(None);
        }
        let width = self.pattern[state.history.len().min(self.pattern.len() - 1)];
        let available = state.tokens.len() + usize::from(current.is_some()) - state.sent;
        if !last && available < width {
            state.tokens.extend(current);
            return Ok(None);
        }
        let count = if state.sent > 0 && last {
            available
        } else {
            width.min(available)
        };
        let codes = if count == 0 {
            Vec::new()
        } else {
            state
                .tokens
                .iter()
                .copied()
                .chain(current)
                .take(state.sent + count)
                .collect()
        };
        let meta = meta(torch, last)?;
        meta.set_item("stream_finished", torch.flag(last)?)?;
        meta.set_item("req_id", [&stream])?;
        meta.set_item("left_context_size", state.sent)?;
        let packet = packet(audio(torch, codes)?, &meta)?;
        let mut history = state.history.clone();
        if count > 0 {
            history.push(count);
        }
        packet.set_item(
            "kv_metadata",
            private(py, &history, &self.pattern, Some(self.crossfade))?,
        )?;
        if let Some(voice) = &state.voice {
            packet.set_item("embed", voice)?;
        }
        // Commit only after the cumulative prefix and all metadata exist.
        state.voice = None;
        state.closed = last;
        if !last {
            state.tokens.extend(current);
            state.history = history;
            state.sent += count;
        }
        Ok(Some(packet))
    }
}
