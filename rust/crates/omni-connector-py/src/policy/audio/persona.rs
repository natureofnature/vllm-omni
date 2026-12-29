// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! PersonaPlex emits the first agent codebook at t and the other seven at
//! t+1. The final successor row of one packet starts the next packet.

use super::*;

struct Persona {
    torch: Py<PyModule>,
    windows: HashMap<String, Window>,
    chunk: usize,
    initial: usize,
}

pub(in crate::policy) fn persona_stream(
    _: &str,
    config: Config<'_, '_>,
) -> PyResult<Box<dyn StagePolicy>> {
    Ok(Box::new(Persona {
        torch: config.extra.py().import("torch")?.unbind(),
        windows: HashMap::new(),
        chunk: schedule::width(config.extra, "codec_chunk_frames", 25)?,
        initial: setting(config.extra, "initial_codec_chunk_frames", 0)?,
    }))
}

pub(in crate::policy) fn persona_full(
    _: &str,
    config: Config<'_, '_>,
) -> PyResult<Box<dyn StagePolicy>> {
    Ok(Box::new(Persona {
        torch: config.extra.py().import("torch")?.unbind(),
        windows: HashMap::new(),
        chunk: 0,
        initial: 0,
    }))
}

fn agent_codes<'py>(
    torch: Torch<'_, 'py>,
    audio: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    if !torch.is_tensor(audio)?
        || !audio.getattr("ndim")?.eq(2)?
        || rows(audio)? < 2
        || numel(audio)? == 0
    {
        return long_tensor(torch, "empty", 0);
    }
    let width = audio.call_method1("size", (1,))?.extract::<usize>()?.min(8);
    let agent = cpu(audio)?
        .call_method0("long")?
        .call_method1("narrow", (1, 0, width))?;
    let valid = agent.call_method1("ge", (0,))?.call_method1("all", (1,))?;
    let agent = agent.get_item(valid)?;
    let n = rows(&agent)?;
    if n < 2 {
        return long_tensor(torch, "empty", 0);
    }
    let current = agent
        .call_method1("narrow", (0, 0, n - 1))?
        .call_method1("narrow", (1, 0, 1))?;
    let next = agent
        .call_method1("narrow", (0, 1, n - 1))?
        .call_method1("narrow", (1, 1, width - 1))?;
    torch
        .0
        .call_method1("cat", ((current, next), 1))?
        .call_method1("transpose", (0, 1))?
        .call_method0("flatten")
}

fn source<'py>(step: &Step<'_, 'py>, full: bool) -> PyResult<Bound<'py, PyAny>> {
    let extract = |data: &Bound<'py, PyAny>| {
        let nested = get(&get(data, "codes")?, "audio")?;
        if nested.is_none() {
            get(data, "codes.audio")
        } else {
            Ok(nested)
        }
    };
    for name in ["additional_information", "additional_information_cpu"] {
        if !full && name == "additional_information_cpu" {
            break;
        }
        let src = attr(step.request, name)?;
        if src.is_instance_of::<PyDict>() {
            let codes = extract(&src)?;
            if !codes.is_none() {
                return Ok(codes);
            }
        }
    }
    extract(step.output)
}

impl StagePolicy for Persona {
    fn build<'py>(&mut self, step: Step<'_, 'py>) -> PyResult<Payload<'py>> {
        let py = step.output.py();
        let torch = Torch(self.torch.bind(py));
        let audio = source(&step, self.chunk == 0)?;
        if self.chunk == 0 {
            return Ok(Some(packet(
                agent_codes(torch, &audio)?,
                &meta(torch, true)?,
            )?));
        }
        let id = step
            .request
            .getattr("external_req_id")?
            .extract::<String>()?;
        let finished = step.finished && !attr(step.request, "resumable")?.is_truthy()?;
        let window = self.windows.entry(id.clone()).or_default();
        let valid = field(step.output, "meta", "codec_frame_valid")?;
        let live = !torch.is_tensor(&valid)?
            || (numel(&valid)? > 0
                && valid
                    .call_method1("reshape", (-1,))?
                    .get_item(-1)?
                    .is_truthy()?);
        if live && torch.is_tensor(&audio)? && numel(&audio)? > 0 {
            let last = if audio.getattr("ndim")?.eq(2)? {
                audio.get_item(-1)?
            } else {
                audio.call_method0("flatten")?
            };
            window.push(cpu(&last)?.call_method0("long")?);
        }
        let available = window.pending().saturating_sub(1);
        let target = if window.sent == 0 && self.initial > 0 {
            self.initial
        } else {
            self.chunk
        };
        if !finished && available < target {
            let info = meta(torch, false)?;
            info.set_item("is_segment_finished", torch.flag(false)?)?;
            let payload = PyDict::new(py);
            payload.set_item("meta", info)?;
            return Ok(Some(payload));
        }
        let count = if finished { available } else { target };
        let codes = if count > 0 {
            agent_codes(torch, &window.stack(torch, 0, count + 1, true)?)?
        } else {
            long_tensor(torch, "empty", 0)?
        };
        let result = packet(codes, &meta(torch, finished)?)?;
        window.advance(count, 0, finished);
        if finished {
            self.windows.remove(&id);
        }
        Ok(Some(result))
    }

    // A resumable segment deliberately keeps the successor row.
    fn clear(&mut self, stream: &str) {
        self.windows.remove(stream);
    }
}

struct Prompt;

pub(in crate::policy) fn persona_input() -> Box<dyn InputTransform> {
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
        let result = PyList::empty(py);
        for source in sources.try_iter()? {
            let source = source?;
            if !attr(&source, "finished")?.is_truthy()? {
                continue;
            }
            let output = source.getattr("outputs")?.get_item(0)?;
            let mut ids = attr(&output, "cumulative_token_ids")?;
            if ids.is_none() || ids.is_empty()? {
                ids = attr(&output, "token_ids")?;
            }
            let size = if ids.is_none() {
                0
            } else {
                ids.len()?.saturating_sub(1)
            };
            let count = size
                .checked_mul(8)
                .ok_or_else(|| PyValueError::new_err("PersonaPlex prompt size overflow"))?;
            result.append(placeholder(py, count)?)?;
        }
        Ok(result)
    }
}
