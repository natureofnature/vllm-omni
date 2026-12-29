// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use super::*;
use pyo3::exceptions::PyKeyError;

// Chatterbox S3Gen constants are shared by every T3 checkpoint.
const LIMIT: i64 = 6561;
const LOOKAHEAD: usize = 3;

fn code(&id: &i64) -> Option<i64> {
    (id < LIMIT).then_some(id)
}

fn voice<'py>(info: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    let reference = PyDict::new(info.py());
    for key in ["speech_token", "speech_feat", "embedding"] {
        let value = if info.is_instance_of::<PyDict>() {
            info.get_item("embed")?.get_item(key)?
        } else {
            additional(info, &format!("embed.{key}"))?
        };
        if value.is_none() {
            return Err(PyKeyError::new_err(format!(
                "missing Chatterbox embed.{key}"
            )));
        }
        reference.set_item(key, value)?;
    }
    Ok(reference)
}

struct Schedule {
    initial: usize,
    growth: usize,
    maximum: usize,
    left: usize,
}

struct Window {
    prefix: Prefix,
    sent: usize,
    left: usize,
    hop: usize,
    width: usize,
    closed: bool,
    reference: Option<Py<PyDict>>,
}

impl Window {
    fn new(request: &Bound<'_, PyAny>, schedule: &Schedule) -> PyResult<Self> {
        let info = request.getattr("additional_information")?;
        let reference = voice(&info)?;
        if info.is_instance_of::<PyDict>() {
            // Unlike the serialized form, a plain dictionary can alias
            // mutable tensors owned by the requester across chunk calls.
            let module = info.py().import("torch")?;
            let torch = Torch(&module);
            for (name, value) in reference.iter() {
                if torch.is_tensor(&value)? {
                    reference.set_item(name, cpu(&value)?.call_method0("clone")?)?;
                }
            }
        }
        let tokens = reference
            .get_item("speech_token")?
            .ok_or_else(|| PyKeyError::new_err("speech_token"))?;
        let length = tokens.getattr("shape")?.get_item(1)?.extract::<usize>()?;
        let initial = schedule.initial;
        let padding = (initial - length % initial) % initial;
        let hop = initial
            .checked_add(padding)
            .ok_or_else(|| PyValueError::new_err("Chatterbox width overflow"))?;
        Ok(Self {
            prefix: Prefix::default(),
            sent: 0,
            left: 0,
            hop,
            width: initial,
            closed: false,
            reference: Some(reference.unbind()),
        })
    }

    fn accept(&mut self, step: &Step<'_, '_>) -> PyResult<()> {
        let prefix = token_prefix(step)?;
        if step.history.is_some() || prefix.len() > self.prefix.seen {
            return self.prefix.append(&prefix, code);
        }
        // Python captures can switch to only a count and last token after
        // the first emission. A live producer always lends the full prefix.
        let count = step
            .request
            .getattr("output_token_count")?
            .extract::<usize>()?;
        if count == self.prefix.seen {
            return Ok(());
        }
        if self.prefix.seen.checked_add(1) != Some(count) {
            return Err(PyRuntimeError::new_err(
                "Chatterbox token snapshot would leave missing speech tokens",
            ));
        }
        let last = step.request.getattr("last_output_token_id")?.extract()?;
        self.prefix.pending.extend(code(&last));
        self.prefix.seen = count;
        Ok(())
    }

    fn emit<'py>(
        &mut self,
        torch: Torch<'_, 'py>,
        schedule: &Schedule,
        last: bool,
    ) -> PyResult<Payload<'py>> {
        let pending = &mut self.prefix.pending;
        let end = if last {
            pending.len()
        } else {
            let end = self.left.saturating_add(self.hop).saturating_add(LOOKAHEAD);
            if pending.len() < end {
                return Ok(None);
            }
            end
        };
        let info = meta(torch, last)?;
        info.set_item("left_context_size", self.left)?;
        info.set_item("num_processed_tokens", self.sent - self.left)?;
        info.set_item("stream_finished", torch.flag(last)?)?;
        let codes = audio(torch, pending.range(..end).copied().collect())?;
        let packet = packet(codes, &info)?;
        if let Some(reference) = &self.reference {
            packet.set_item("embed", reference.bind(packet.py()))?;
        }
        self.reference = None;
        if last {
            self.closed = true;
            pending.clear();
        } else {
            self.sent += self.hop;
            let left = self.sent.min(schedule.left);
            pending.drain(..self.left + self.hop - left);
            self.left = left;
            self.width = self
                .width
                .saturating_mul(schedule.growth)
                .min(schedule.maximum);
            self.hop = self.width;
        }
        Ok(Some(packet))
    }
}

struct Chatter {
    torch: Py<PyModule>,
    schedule: Schedule,
    streams: HashMap<String, Window>,
}

pub(in crate::policy) fn chatter_stream(
    _: &str,
    config: Config<'_, '_>,
) -> PyResult<Box<dyn StagePolicy>> {
    let required = |name: &'static str| {
        let value = config
            .extra
            .get_item(name)?
            .ok_or_else(|| PyKeyError::new_err(name))?;
        value
            .extract::<usize>()
            .map_err(|_| PyValueError::new_err(format!("invalid Chatterbox {name}")))
    };
    let schedule = Schedule {
        initial: required("codec_chunk_frames")?,
        maximum: required("codec_max_chunk_frames")?,
        growth: required("codec_stream_scale_factor")?,
        left: required("codec_left_context_frames")?,
    };
    if schedule.initial == 0 || schedule.maximum == 0 || schedule.growth == 0 {
        return Err(PyValueError::new_err(
            "Chatterbox chunk widths and growth must be positive",
        ));
    }
    Ok(Box::new(Chatter {
        torch: config.model.py().import("torch")?.unbind(),
        schedule,
        streams: HashMap::new(),
    }))
}

impl StagePolicy for Chatter {
    // T3 usually sends a false codec_frame_valid sentinel. Token history is
    // authoritative even when the runner elides that empty payload.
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
        let stream = step
            .request
            .getattr("external_req_id")?
            .extract::<String>()?;
        if stream.ends_with("__cfg_uncond") {
            return Ok(None);
        }
        let state = match self.streams.entry(stream) {
            std::collections::hash_map::Entry::Occupied(value) => value.into_mut(),
            std::collections::hash_map::Entry::Vacant(value) => {
                value.insert(Window::new(step.request, &self.schedule)?)
            }
        };
        if state.closed {
            return Ok(None);
        }
        state.accept(&step)?;
        state.emit(
            Torch(self.torch.bind(step.request.py())),
            &self.schedule,
            step.finished,
        )
    }
}

struct Prompt;

pub(in crate::policy) fn chatter_input() -> Box<dyn InputTransform> {
    Box::new(Prompt)
}

impl InputTransform for Prompt {
    fn transform<'py>(
        &mut self,
        sources: &Bound<'py, PyAny>,
        prompt: Option<&Bound<'py, PyAny>>,
        _: bool,
        _: Option<usize>,
    ) -> PyResult<Bound<'py, PyList>> {
        let py = sources.py();
        let module = py.import("torch")?;
        let torch = Torch(&module);
        let result = PyList::empty(py);
        let info = prompt
            .ok_or_else(|| PyValueError::new_err("Chatterbox requires a reference prompt"))?
            .get_item("additional_information")?;
        info.get_item("embed")?;
        for item in sources.try_iter()? {
            let source = item?;
            if !source.getattr("finished")?.is_truthy()? {
                continue;
            }
            let ids = source
                .getattr("outputs")?
                .get_item(0)?
                .getattr("cumulative_token_ids")?;
            let ids: Vec<_> = tokens(&ids)?.iter().filter_map(code).collect();
            if ids.is_empty() {
                continue;
            }
            let request = placeholder(py, 0)?;
            let metadata = PyDict::new(py);
            metadata.set_item("stream_finished", torch.flag(true)?)?;
            metadata.set_item("left_context_size", 0)?;
            metadata.set_item("num_processed_tokens", 0)?;
            let context = PyDict::new(py);
            context.set_item("embed", voice(&info)?)?;
            context.set_item("meta", metadata)?;
            request.set_item("prompt_token_ids", ids)?;
            request.set_item("additional_information", context)?;
            result.append(request)?;
        }
        Ok(result)
    }
}
