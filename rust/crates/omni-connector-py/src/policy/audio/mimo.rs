// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! MiMo's vocoder receives time-major groups. Each group is a padded
//! column-major flattening of the source's 8 × 4 code matrix.

use super::*;

const PAD: i64 = 151667;
const MAX_TOKENS: usize = 18192;

fn padded<'py>(torch: Torch<'_, 'py>, codes: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let shape = codes.getattr("shape")?.extract::<Vec<usize>>()?;
    if shape.len() < 2 || shape.last() != Some(&4) {
        return Err(PyValueError::new_err(
            "MiMo codec matrix requires four columns",
        ));
    }
    let rows = shape[shape.len() - 2];
    let groups = codes.call_method1("reshape", (-1, rows, 4))?;
    let count = groups.call_method1("size", (0,))?;
    let padding = codes.call_method1("new_full", ((count, 1, 4), PAD))?;
    torch
        .0
        .call_method1("cat", ((padding, groups), 1))?
        .call_method1("transpose", (1, 2))?
        .call_method0("flatten")
}

fn filtered<'py>(
    torch: Torch<'_, 'py>,
    audio: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    if !torch.is_tensor(audio)? || numel(audio)? == 0 {
        return Ok(None);
    }
    let mut codes = cpu(audio)?.call_method0("long")?;
    if codes.getattr("ndim")?.eq(4)? {
        let keep = codes.call_method1("any", ((1, 2, 3),))?;
        codes = codes.get_item(keep)?;
    }
    Ok(Some(codes))
}

struct MiMo {
    torch: Py<PyModule>,
    streaming: Option<Widths>,
    windows: HashMap<String, Window>,
}

struct Widths {
    chunk: usize,
    left: usize,
    terminal_chunk: usize,
    terminal_left: usize,
}

pub(in crate::policy) fn mimo_full(
    _: &str,
    config: Config<'_, '_>,
) -> PyResult<Box<dyn StagePolicy>> {
    Ok(Box::new(MiMo {
        torch: config.extra.py().import("torch")?.unbind(),
        streaming: None,
        windows: HashMap::new(),
    }))
}

pub(in crate::policy) fn mimo_stream(
    _: &str,
    config: Config<'_, '_>,
) -> PyResult<Box<dyn StagePolicy>> {
    let extra = config.extra;
    let mut chunk = setting(extra, "codec_chunk_frames", 10)?;
    let mut left = setting(extra, "codec_left_context_frames", 40)?;
    if chunk < 3 {
        log(
            extra.py(),
            "warning",
            &format!("codec_chunk_frames={chunk} is below minimum 3, falling back to 10"),
        )?;
        chunk = 10;
    }
    if left < 40 {
        log(
            extra.py(),
            "warning",
            &format!("codec_left_context_frames={left} is below minimum 40, falling back to 40"),
        )?;
        left = 40;
    }
    // The reference's no-output terminal callback has its own raw defaults.
    // Keep enough history to replay the final attention window in either mode.
    let terminal_chunk = schedule::width(extra, "codec_chunk_frames", 3)?;
    let terminal_left = setting(extra, "codec_left_context_frames", 3)?;
    Ok(Box::new(MiMo {
        torch: extra.py().import("torch")?.unbind(),
        streaming: Some(Widths {
            chunk,
            left,
            terminal_chunk,
            terminal_left,
        }),
        windows: HashMap::new(),
    }))
}

fn group<'py>(
    torch: Torch<'_, 'py>,
    value: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    if value.is_none() {
        return Ok(None);
    }
    let codes = cpu(&torch.0.call_method1("as_tensor", (value,))?)?.call_method0("long")?;
    let shape = codes.getattr("shape")?.extract::<Vec<usize>>()?;
    // MiMo splits (num_requests, 1, 8, 4) at the model boundary. A
    // callback is exactly one group's worth of samples in the decoder's
    // left-context units. A multi-group callback can mix request data.
    if shape == [0] {
        return Ok(None);
    }
    if shape != [1, 8, 4] && shape != [1, 1, 8, 4] {
        return Err(PyValueError::new_err(format!(
            "MiMo streaming expects one [8, 4] group per request, got {shape:?}"
        )));
    }
    Ok(Some(padded(torch, &codes)?))
}

impl StagePolicy for MiMo {
    fn build<'py>(&mut self, step: Step<'_, 'py>) -> PyResult<Payload<'py>> {
        let py = step.output.py();
        let torch = Torch(self.torch.bind(py));
        let audio = field(step.output, "codes", "audio")?;
        let Some(widths) = &self.streaming else {
            let Some(codes) = filtered(torch, &audio)? else {
                log(py, "warning", "MiMo missing/empty codes.audio")?;
                return Ok(None);
            };
            if numel(&codes)? == 0 {
                log(
                    py,
                    "warning",
                    "MiMo codec_codes empty after filtering zero rows",
                )?;
                return Ok(None);
            }
            let flat = padded(torch, &codes)?;
            let body = slice(&flat, 0, MAX_TOKENS as isize)?.call_method0("tolist")?;
            return Ok(Some(packet(body, &meta(torch, true)?)?));
        };
        let id = step
            .request
            .getattr("external_req_id")?
            .extract::<String>()?;
        let (chunk, left) = if step.output.is_instance_of::<PyDict>() {
            (widths.chunk, widths.left)
        } else {
            (widths.terminal_chunk, widths.terminal_left)
        };
        let frame = match group(torch, &audio) {
            Ok(frame) => frame,
            Err(error) => {
                self.windows.remove(&id);
                return Err(error);
            }
        };
        if frame.is_none() && !step.finished {
            return Ok(None);
        }
        let window = self.windows.entry(id.clone()).or_default();
        if let Some(frame) = frame {
            window.push(frame);
        }
        let length = window.total();
        let info = meta(torch, step.finished)?;
        if length == 0 {
            self.windows.remove(&id);
            return Ok(Some(packet(long_tensor(torch, "empty", 0)?, &info)?));
        }
        let pending = length % chunk;
        if pending != 0 && !step.finished {
            return Ok(None);
        }
        // On an exact boundary the decoder deliberately replays the final
        // chunk with context. An empty sentinel would cut off the tail.
        let count = if pending == 0 { chunk } else { pending };
        let context = (length - count).min(left);
        let flat = window
            .tail(torch, context + count)?
            .call_method0("flatten")?;
        info.set_item("left_context_size", context)?;
        info.set_item("codec_chunk_frames", chunk)?;
        info.set_item("codec_left_context_frames", left)?;
        info.set_item("code_flat_numel", numel(&flat)?)?;
        let result = packet(flat, &info)?;
        let keep = widths
            .chunk
            .saturating_add(widths.left)
            .max(widths.terminal_chunk.saturating_add(widths.terminal_left));
        window.advance(window.pending(), keep, step.finished);
        if step.finished {
            self.windows.remove(&id);
        }
        Ok(Some(result))
    }

    fn clear(&mut self, stream: &str) {
        self.windows.remove(stream);
    }
    fn reset_segment(&mut self, stream: &str) {
        self.clear(stream);
    }
}

struct Prompt;

pub(in crate::policy) fn mimo_input() -> Box<dyn InputTransform> {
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
            let output = item?.getattr("outputs")?.get_item(0)?;
            let audio = get(
                &get(&attr(&output, "multimodal_output")?, "codes")?,
                "audio",
            )?;
            let mut length = 0;
            if let Some(codes) = filtered(torch, &audio)? {
                let batch = if codes.getattr("ndim")?.eq(0)? {
                    1
                } else {
                    rows(&codes)?
                };
                length = numel(&codes)?
                    .saturating_add(batch.saturating_mul(4))
                    .min(MAX_TOKENS);
            }
            result.append(placeholder(py, length)?)?;
        }
        Ok(result)
    }
}
