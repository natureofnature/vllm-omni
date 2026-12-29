// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use super::*;
use crate::policy::Cohort;
use control::{Controller, Schedule};
use std::collections::HashMap;

#[derive(Default)]
struct Window {
    frames: Vec<Py<PyAny>>,
    reference: Option<Py<PyAny>>,
    initial: Option<usize>,
    chunks: usize,
    controller: Option<Controller>,
}

impl Window {
    fn active(&self) -> bool {
        !self.frames.is_empty() || self.chunks != 0
    }

    fn advance_segment(&mut self) {
        self.frames.clear();
        self.chunks = 0;
        self.controller = None;
    }
}

pub(super) struct Streaming {
    torch: Py<PyModule>,
    schedule: Schedule,
    windows: HashMap<String, Window>,
    prepared: HashMap<String, PyResult<Option<Py<PyAny>>>>,
    active_hint: Option<usize>,
}

fn flag(torch: Torch<'_, '_>, value: &Bound<'_, PyAny>, allow_empty: bool) -> PyResult<bool> {
    if !torch.is_tensor(value)? {
        return value.is_truthy();
    }
    if numel(value)? == 0 {
        return if allow_empty {
            Ok(false)
        } else {
            Err(PyValueError::new_err("codec_frame_valid must not be empty"))
        };
    }
    value
        .call_method1("reshape", (-1,))?
        .get_item(-1)?
        .call_method0("item")?
        .is_truthy()
}

fn frame<'py>(
    torch: Torch<'_, 'py>,
    output: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let audio = field(output, "codes", "audio")?;
    if !torch.is_tensor(&audio)? || numel(&audio)? == 0 {
        return Ok(None);
    }
    let row = match audio.getattr("ndim")?.extract::<usize>()? {
        1 => audio,
        2 => audio.get_item(-1)?,
        _ => {
            return Err(PyValueError::new_err(
                "Invalid audio_codes shape for Qwen3-TTS async_chunk",
            ))
        }
    };
    let row = row.call_method0("long")?.call_method1("reshape", (-1,))?;
    let valid = field(output, "meta", "codec_frame_valid")?;
    let include = if valid.is_none() {
        row.call_method0("any")?.call_method0("item")?.is_truthy()?
    } else {
        flag(torch, &valid, false)?
    };
    if !include {
        return Ok(None);
    }
    Ok(Some(cpu(&row)?.call_method0("contiguous")?))
}

fn first_chunk(
    schedule: &Schedule,
    state: &mut Window,
    entries: &Bound<'_, PyAny>,
    active: usize,
) -> PyResult<usize> {
    let values = metadata::list(entries, "initial_codec_chunk_frames")?;
    if !schedule.adaptive {
        if !values.is_none() && values.len()? == 1 {
            return Ok(integer(&values.get_item(0)?)
                .map_err(|_| PyValueError::new_err("invalid initial_codec_chunk_frames"))?
                .min(schedule.steady));
        }
        if schedule.initial > 0 || !schedule.ramp.is_empty() {
            return Ok(schedule.initial);
        }
    }
    Ok(*state
        .initial
        .get_or_insert_with(|| schedule.dynamic(active)))
}

fn full_utterance(entries: &Bound<'_, PyAny>) -> PyResult<bool> {
    let values = metadata::list(entries, "full_utterance_decode")?;
    Ok(values.is_instance_of::<PyList>()
        && !values.is_empty()?
        && values
            .get_item(0)?
            .cast::<PyBool>()
            .is_ok_and(|v| v.is_true()))
}

impl Streaming {
    pub fn new(config: Config<'_, '_>) -> PyResult<Self> {
        Ok(Self {
            torch: config.extra.py().import("torch")?.unbind(),
            schedule: Schedule::read(config)?,
            windows: HashMap::new(),
            prepared: HashMap::new(),
            active_hint: None,
        })
    }
}

impl StagePolicy for Streaming {
    fn begin_cohort(&mut self, inputs: &mut Cohort<'_, '_>) {
        if !self.schedule.adaptive && (self.schedule.initial != 0 || !self.schedule.ramp.is_empty())
        {
            return;
        }
        // MRv2 appends the cohort's selected codec frames before choosing
        // dynamic IC. Cache only first-frame selections to avoid a duplicate
        // device read. Each malformed row still fails on its own request.
        let mut added = 0;
        for (stream, data) in inputs {
            if self.windows.get(stream).is_some_and(Window::active) {
                continue;
            }
            let torch = Torch(self.torch.bind(data.py()));
            let selected = frame(torch, data).map(|f| f.map(Bound::unbind));
            added += usize::from(matches!(selected, Ok(Some(_))));
            self.prepared.insert(stream.to_owned(), selected);
        }
        if !self.prepared.is_empty() {
            self.active_hint = Some(added + self.windows.values().filter(|w| w.active()).count());
        }
    }

    fn end_cohort(&mut self) {
        self.prepared.clear();
        self.active_hint = None;
    }

    fn build<'py>(&mut self, step: Step<'_, 'py>) -> PyResult<Payload<'py>> {
        let py = step.output.py();
        let torch = Torch(self.torch.bind(py));
        let stream = step
            .request
            .getattr("external_req_id")?
            .extract::<String>()?;
        let finished = step.finished || attr(step.request, "is_segment_finished")?.is_truthy()?;
        if step.output.is_none() && !finished {
            return Ok(None);
        }
        let frame = match self.prepared.remove(&stream) {
            Some(selected) => selected?,
            None => frame(torch, step.output)?.map(Bound::unbind),
        };
        let active = if (self.schedule.adaptive
            || (self.schedule.initial == 0 && self.schedule.ramp.is_empty()))
            && self
                .windows
                .get(&stream)
                .is_none_or(|w| w.initial.is_none())
        {
            self.active_hint.unwrap_or_else(|| {
                self.windows.values().filter(|w| w.active()).count()
                    + usize::from(
                        frame.is_some() && !self.windows.get(&stream).is_some_and(Window::active),
                    )
            })
        } else {
            0
        };
        let state = self.windows.entry(stream.clone()).or_default();
        if let Some(frame) = frame {
            state.frames.push(frame);
        }
        if state.reference.is_none() {
            let reference = field(step.output, "codes", "ref")?;
            if torch.is_tensor(&reference)? && numel(&reference)? > 0 {
                state.reference = Some(
                    cpu(&reference)?
                        .call_method0("long")?
                        .call_method0("contiguous")?
                        .unbind(),
                );
            }
        }
        let entries = metadata::entries(step.request)?;
        let initial = first_chunk(&self.schedule, state, &entries, active)?;
        let all = full_utterance(&entries)?;
        let new_frames = state.frames.len();
        if !finished && (all || new_frames == 0) {
            return Ok(None);
        }
        let decision_at = if self.schedule.adaptive {
            step.observed_at.unwrap_or_else(|| self.schedule.now())
        } else {
            0.0
        };
        let target =
            self.schedule
                .target(initial, state.chunks, &mut state.controller, decision_at);
        if !finished && new_frames < target {
            return Ok(None);
        }
        let meta = PyDict::new(py);
        meta.set_item("request_id", &stream)?;
        meta.set_item("finished", torch.flag(finished)?)?;
        meta.set_item("left_context_size", 0)?;
        if finished {
            metadata::segment(&meta, step.request)?;
        }
        if new_frames == 0 {
            return packet(long_tensor(torch, "empty", 0)?, &meta).map(Some);
        }
        if self.schedule.adaptive && !all {
            let now = step.observed_at.unwrap_or_else(|| self.schedule.now());
            Controller::record(&mut state.controller, new_frames, target, decision_at, now);
        }
        let pending = PyList::new(py, state.frames.iter().map(|f| f.bind(py)))?;
        let mut codes = torch.0.call_method1("stack", (pending,))?;
        if let (0, Some(raw)) = (state.chunks, state.reference.as_ref()) {
            let width = codes.call_method1("size", (1,))?.extract::<usize>()?;
            if let Some(mut context) = reference(torch, raw.bind(py), width, Some(step.counts))? {
                let keep = self.schedule.reference;
                if keep > 0 && rows(&context)? > keep {
                    context = slice(&context, -(keep as isize), isize::MAX)?;
                }
                let length = rows(&context)?;
                codes = torch.cat(&context, &codes)?;
                meta.set_item("left_context_size", length)?;
                meta.set_item("ref_context_size", length)?;
                meta.set_item("ref_context_request_id", stream)?;
                meta.set_item("ref_context_included", true)?;
            }
        }
        if flag(torch, &field(step.output, "meta", "first_audio")?, true)? {
            meta.set_item("first_audio", torch.flag(true)?)?;
        }
        metadata::text_count(&meta, &entries)?;
        let audio = codes
            .call_method1("transpose", (0, 1))?
            .call_method1("reshape", (-1,))?;
        let result = packet(audio, &meta)?;
        metadata::voice(&result, &entries)?;
        state.chunks += 1;
        state.frames.clear();
        Ok(Some(result))
    }

    fn reset_segment(&mut self, stream: &str) {
        if let Some(state) = self.windows.get_mut(stream) {
            state.advance_segment();
        }
    }

    fn clear(&mut self, stream: &str) {
        self.windows.remove(stream);
    }
}
