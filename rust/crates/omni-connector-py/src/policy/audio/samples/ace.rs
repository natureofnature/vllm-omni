// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use super::*;
use pyo3::types::{PyInt, PyTuple};

// Checkpoint token IDs and the acoustic timeline's first/context hop.
const FIRST: i64 = 248_077;
const LAST: i64 = FIRST + 32_768 - 1;
const CONTEXT: usize = 256;
const HOP: usize = 512;

#[derive(Clone, Copy, Eq, PartialEq)]
struct Range(i64, i64);

impl Range {
    fn read(extra: &Bound<'_, PyAny>) -> PyResult<Self> {
        if !extra.is_truthy()?
            || !extra.contains("ace_music_token_start")?
            || !extra.contains("ace_music_token_end")?
        {
            return Ok(Self(FIRST, LAST));
        }
        let int = extra.py().import("builtins")?.getattr("int")?;
        let first = int
            .call1((extra.get_item("ace_music_token_start")?,))?
            .extract::<i64>()?;
        let last = int
            .call1((extra.get_item("ace_music_token_end")?,))?
            .extract::<i64>()?;
        if last.checked_sub(first).is_none() {
            return Err(PyValueError::new_err("ACE music token range overflow"));
        }
        Ok(Self(first, last))
    }
    fn code(self, &token: &i64) -> Option<i64> {
        (self.0..=self.1).contains(&token).then(|| token - self.0)
    }
}

fn condition(request: &Bound<'_, PyAny>) -> PyResult<Option<String>> {
    let info = attr(request, "additional_information")?;
    let mut value = additional(&info, "ace_condition_json")?;
    if (value.is_instance_of::<PyList>() || value.is_instance_of::<PyTuple>())
        && !value.is_empty()?
    {
        value = value.get_item(0)?;
    }
    Ok(value.extract::<String>().ok().filter(|v| !v.is_empty()))
}

struct Span {
    index: usize,
    start: usize,
    count: usize,
    last: bool,
}

fn payload<'py>(
    torch: Torch<'_, 'py>,
    request: &Bound<'py, PyAny>,
    id: &str,
    codes: Vec<i64>,
    span: Span,
    streaming: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let py = request.py();
    let meta = PyDict::new(py);
    let flag = torch.flag(span.last)?;
    if streaming {
        meta.set_item("finished", &flag)?;
    }
    meta.set_item("stream_finished", flag)?;
    meta.set_item("last_chunk", span.last)?;
    meta.set_item("req_id", [id])?;
    meta.set_item("chunk_seq", span.index)?;
    meta.set_item("num_processed_tokens", span.start)?;
    meta.set_item("codec_chunk_frames", span.count)?;
    let seed = attr(&attr(request, "sampling_params")?, "seed")?;
    if seed.is_instance_of::<PyInt>() {
        meta.set_item(
            "audio_seed",
            py.import("builtins")?.getattr("int")?.call1((seed,))?,
        )?;
    } else {
        meta.set_item("audio_seed", 42)?;
    }
    if span.index == 0 {
        if let Some(json) = condition(request)? {
            meta.set_item("ace_condition_json", json)?;
        }
    }
    if codes.is_empty() {
        let payload = PyDict::new(py);
        payload.set_item("meta", meta)?;
        Ok(payload)
    } else {
        packet(audio(torch, codes)?.call_method1("unsqueeze", (1,))?, &meta)
    }
}

#[derive(Default)]
struct Timeline {
    prefix: Prefix,
    index: usize,
    sent: usize,
    previous: Option<i64>,
    closed: bool,
    ids: Option<Range>,
}

struct Ace {
    torch: Py<PyModule>,
    streams: HashMap<String, Timeline>,
}

pub(in crate::policy) fn ace_stream(
    _: &str,
    config: Config<'_, '_>,
) -> PyResult<Box<dyn StagePolicy>> {
    Ok(Box::new(Ace {
        torch: config.model.py().import("torch")?.unbind(),
        streams: HashMap::new(),
    }))
}

impl StagePolicy for Ace {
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
        let extra = attr(&attr(step.request, "sampling_params")?, "extra_args")?;
        if matches!(
            get(&extra, "ace_stage")?.extract::<&str>(),
            Ok("plan" | "abc")
        ) {
            return Ok(None);
        }
        let stream = step
            .request
            .getattr("external_req_id")?
            .extract::<String>()?;
        let last = finished(&step)?;
        let state = self.streams.entry(stream.clone()).or_default();
        if state.closed {
            return Ok(None);
        }
        let ids = Range::read(&extra)?;
        if state.ids.is_some_and(|prior| prior != ids) {
            return Err(PyValueError::new_err(
                "ACE token vocabulary changed within a request",
            ));
        }
        state.ids = Some(ids);
        state
            .prefix
            .append(&token_prefix(&step)?, |value| ids.code(value))?;
        let count = state.prefix.pending.len();
        let total = state.sent + count;
        // Skip any crossed trigger when a speculative step supplies a large batch.
        let trigger = if state.sent < CONTEXT {
            CONTEXT
        } else {
            CONTEXT + ((state.sent - CONTEXT) / HOP + 1) * HOP
        };
        if !last && total < trigger {
            return Ok(None);
        }
        let mut codes: Vec<_> = state.prefix.pending.iter().copied().collect();
        let mut start = state.sent;
        // An EOS exactly on a delivered boundary needs one decoder turn.
        // Repeat its final code at the previous position for deduplication.
        if last && codes.is_empty() {
            if let Some(previous) = state.previous {
                codes.push(previous);
                start -= 1;
            }
        }
        let span = Span {
            index: state.index,
            start,
            count,
            last,
        };
        let packet = payload(
            Torch(self.torch.bind(py)),
            step.request,
            &stream,
            codes,
            span,
            true,
        )?;
        state.index += 1;
        state.sent = total;
        state.closed = last;
        state.previous = state.prefix.pending.back().copied();
        state.prefix.pending.clear();
        Ok(Some(packet))
    }
}

struct Prompt;

pub(in crate::policy) fn ace_input() -> Box<dyn InputTransform> {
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
            if !source.getattr("finished")?.is_truthy()? {
                continue;
            }
            let ids = Range::read(&attr(&attr(&source, "sampling_params")?, "extra_args")?)?;
            let generated = source
                .getattr("outputs")?
                .get_item(0)?
                .getattr("token_ids")?;
            let codes: Vec<_> = tokens(&generated)?
                .iter()
                .filter_map(|v| ids.code(v))
                .collect();
            let count = codes.len();
            let span = Span {
                index: 0,
                start: 0,
                count,
                last: true,
            };
            let id = source.getattr("request_id")?.extract::<String>()?;
            let info = payload(torch, &source, &id, codes, span, false)?;
            let prompt = placeholder(py, count.div_ceil(HOP).max(1))?;
            prompt.set_item("additional_information", info)?;
            result.append(prompt)?;
        }
        Ok(result)
    }
}
