// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use super::*;
use std::borrow::Cow;

// Step-Audio2's vocabulary and flow lookahead are fixed model properties.
// Only generated tokens contribute codes, even on multi-turn prompts.
const AUDIO_START: i64 = 151_696;
const AUDIO_EOS: i64 = 6_561;
const CHUNK: usize = 25;
const LOOKAHEAD: usize = 3;

fn code(&value: &i64) -> Option<i64> {
    (AUDIO_START..AUDIO_START + AUDIO_EOS)
        .contains(&value)
        .then(|| value - AUDIO_START)
}

fn snapshot_ids(value: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
    if value.is_instance_of::<pyo3::types::PyInt>() {
        return Ok(vec![value.extract()?]);
    }
    let inner = attr(value, "_x")?;
    tokens(if inner.is_none() { value } else { &inner })
}

fn generated<'a>(step: &Step<'a, '_>) -> PyResult<Cow<'a, [i64]>> {
    if let Some(ids) = step.history {
        return Ok(Cow::Borrowed(ids));
    }
    let mut all = snapshot_ids(&step.request.getattr("all_token_ids")?)?;
    let prompt = snapshot_ids(&step.request.getattr("prompt_token_ids")?)?;
    Ok(Cow::Owned(all.split_off(prompt.len().min(all.len()))))
}

struct StepAudio {
    torch: Py<PyModule>,
    streams: HashMap<String, Prefix>,
}

pub(in crate::policy) fn step_stream(
    _: &str,
    config: Config<'_, '_>,
) -> PyResult<Box<dyn StagePolicy>> {
    Ok(Box::new(StepAudio {
        torch: config.model.py().import("torch")?.unbind(),
        streams: HashMap::new(),
    }))
}

impl StagePolicy for StepAudio {
    fn consumes_tokens(&self) -> bool {
        true
    }
    fn allows_segments(&self) -> bool {
        false
    }

    fn clear(&mut self, stream: &str) {
        self.streams.remove(stream);
    }

    fn build<'py>(&mut self, step: Step<'_, 'py>) -> PyResult<Payload<'py>> {
        let py = step.request.py();
        let torch = Torch(self.torch.bind(py));
        let stream = step
            .request
            .getattr("external_req_id")?
            .extract::<String>()?;
        let last = finished(&step)?;
        let state = self.streams.entry(stream).or_default();
        state.append(&generated(&step)?, code)?;
        let n = if last {
            state.pending.len()
        } else if state.pending.len() < CHUNK + LOOKAHEAD {
            return Ok(None);
        } else {
            CHUNK + LOOKAHEAD
        };
        let codes = state.pending.range(..n).copied().collect();
        let info = meta(torch, last)?;
        // This decoder interprets this field as a final-window flag.
        info.set_item("left_context_size", usize::from(last))?;
        let packet = packet(audio(torch, codes)?, &info)?;
        state.pending.drain(..if last { n } else { CHUNK });
        Ok(Some(packet))
    }
}

struct Prompt;

pub(in crate::policy) fn step_input() -> Box<dyn InputTransform> {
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
        if !sources.is_truthy()? {
            return Err(PyValueError::new_err("source_outputs cannot be empty"));
        }
        let py = sources.py();
        let result = PyList::empty(py);
        for (index, item) in sources.try_iter()?.enumerate() {
            let ids = item?
                .getattr("outputs")?
                .get_item(0)?
                .getattr("token_ids")?;
            let codes: Vec<_> = tokens(&ids)?.iter().filter_map(code).collect();
            if codes.is_empty() {
                let _ = log(
                    py,
                    "info",
                    &format!("Request {index} has no audio tokens, skipping Token2Wav stage"),
                );
                continue;
            }
            let prompt = placeholder(py, 0)?;
            prompt.del_item("mm_processor_kwargs")?;
            prompt.set_item("prompt_token_ids", codes)?;
            result.append(prompt)?;
        }
        Ok(result)
    }
}
