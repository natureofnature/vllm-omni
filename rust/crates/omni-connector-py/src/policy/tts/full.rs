// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use super::*;

pub(super) struct Utterance(pub(super) Py<PyModule>);
pub(super) struct Placeholder;

fn filtered<'py>(raw: &Bound<'py, PyAny>, generated: usize) -> PyResult<Bound<'py, PyAny>> {
    let mut codes = raw.call_method0("long")?;
    if codes.getattr("ndim")?.eq(2)? {
        let nonnegative = codes.call_method1("ge", (0,))?.call_method1("all", (1,))?;
        let active = codes.call_method1("any", (1,))?;
        let in_range = codes
            .call_method1("lt", (2048,))?
            .call_method1("all", (1,))?;
        let mask = nonnegative
            .call_method1("logical_and", (active,))?
            .call_method1("logical_and", (in_range,))?;
        codes = codes.get_item(mask)?;
        // The last output token is the terminal marker.
        let keep = generated.saturating_sub(1);
        if keep > 0 && rows(&codes)? > keep {
            codes = slice(&codes, -(keep as isize), isize::MAX)?;
        }
    }
    Ok(codes)
}

fn dimensions(audio: &Bound<'_, PyAny>) -> PyResult<(usize, usize)> {
    if !audio.getattr("ndim")?.eq(2)? {
        return Ok((0, QUANTIZERS));
    }
    let width = audio.call_method1("size", (1,))?.extract::<usize>()?;
    Ok((rows(audio)?, if width > 0 { width } else { QUANTIZERS }))
}

fn context<'py>(
    torch: Torch<'_, 'py>,
    data: &Bound<'py, PyAny>,
    width: usize,
    counts: Option<&mut Counts>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let mut raw = field(data, "codes", "ref")?;
    if raw.is_instance_of::<PyList>() && !raw.is_empty()? {
        raw = raw.get_item(0)?;
    }
    let mut size = field(data, "meta", "ref_code_len")?;
    if torch.is_tensor(&size)? {
        if numel(&size)? == 0 {
            size = data.py().None().into_bound(data.py());
        } else {
            size = size
                .call_method1("reshape", (-1,))?
                .get_item(-1)?
                .call_method0("item")?;
        }
    }
    let limit = if size.is_none() {
        0
    } else {
        data.py()
            .import("builtins")?
            .getattr("int")?
            .call1((size,))?
            .extract::<isize>()?
            .max(0)
    };
    let Some(reference) = reference(torch, &raw, width, counts)? else {
        return Ok(None);
    };
    if limit > 0 && rows(&reference)? > limit as usize {
        Ok(Some(slice(&reference, 0, limit)?))
    } else {
        Ok(Some(reference))
    }
}

impl StagePolicy for Utterance {
    fn build<'py>(&mut self, step: Step<'_, 'py>) -> PyResult<Payload<'py>> {
        let py = step.output.py();
        let torch = Torch(self.0.bind(py));
        let meta = PyDict::new(py);
        meta.set_item("finished", torch.flag(true)?)?;
        let raw = field(step.output, "codes", "audio")?;
        // An empty full handoff would park the decoder forever. Preserve the
        // reference's one valid placeholder frame, including its exact width.
        let mut empty = |reason: &str| {
            step.counts.placeholder_frames += 1;
            warning(
                py,
                &format!(
                    "Qwen3-TTS {reason}, emitting one placeholder codec frame for {}",
                    attr(step.request, "external_req_id")?
                ),
            )?;
            packet(long_tensor(torch, "ones", QUANTIZERS)?, &meta).map(Some)
        };
        if !torch.is_tensor(&raw)? || numel(&raw)? == 0 {
            return empty("missing or empty codes.audio");
        }
        let ids = attr(step.request, "output_token_ids")?;
        let mut codes = filtered(&raw, if ids.is_none() { 0 } else { ids.len()? })?;
        if numel(&codes)? == 0 {
            return empty("audio empty after codec filter");
        }
        let (_, width) = dimensions(&codes)?;
        if let Some(reference) = context(torch, step.output, width, Some(step.counts))? {
            meta.set_item("left_context_size", rows(&reference)?)?;
            let reference = reference.call_method1("to", (codes.getattr("device")?,))?;
            codes = torch.cat(&reference, &codes)?;
        }
        let audio = codes
            .call_method1("transpose", (0, 1))?
            .call_method0("cpu")?
            .call_method1("reshape", (-1,))?
            .call_method0("contiguous")?;
        metadata::text_count(&meta, &metadata::entries(step.request)?)?;
        packet(audio, &meta).map(Some)
    }
}

impl InputTransform for Placeholder {
    fn transform<'py>(
        &mut self,
        sources: &Bound<'py, PyAny>,
        prompt: Option<&Bound<'py, PyAny>>,
        _: bool,
        _: Option<usize>,
    ) -> PyResult<Bound<'py, PyList>> {
        let py = sources.py();
        let library = py.import("torch")?;
        let torch = Torch(&library);
        let result = PyList::empty(py);
        for (index, source) in sources.try_iter()?.enumerate() {
            let source = source?;
            if !source.getattr("finished")?.is_truthy()? {
                continue;
            }
            let output = source.getattr("outputs")?.get_item(0)?;
            let mm = attr(&output, "multimodal_output")?;
            let ids = attr(&output, "cumulative_token_ids")?;
            let audio = field(&mm, "codes", "audio")?;
            let (frames, width) = if torch.is_tensor(&audio)? && numel(&audio)? > 0 {
                dimensions(&filtered(
                    &audio,
                    if ids.is_none() { 0 } else { ids.len()? },
                )?)?
            } else {
                (0, QUANTIZERS)
            };
            let left = context(torch, &mm, width, None)?
                .map(|codes| rows(&codes))
                .transpose()?
                .unwrap_or_default();
            let count = frames
                .checked_add(left)
                .and_then(|n| n.checked_mul(width))
                .ok_or_else(|| PyValueError::new_err("decoder prompt length overflow"))?;
            let additional = PyDict::new(py);
            if left > 0 {
                let meta = PyDict::new(py);
                meta.set_item("left_context_size", left)?;
                additional.set_item("meta", meta)?;
            }
            if let Some(p) = prompt {
                let item = if p.is_instance_of::<PyList>() && index < p.len()? {
                    p.get_item(index)?
                } else {
                    p.clone()
                };
                let info = get(&item, "additional_information")?;
                for key in ["speaker", "language"] {
                    let value = get(&info, key)?;
                    if value.is_instance_of::<PyList>() && !value.is_empty()? {
                        additional.set_item(key, value)?;
                    }
                }
            }
            let item = PyDict::new(py);
            let one = PyList::new(py, [0])?;
            item.set_item("prompt_token_ids", one.call_method1("__mul__", (count,))?)?;
            item.set_item(
                "additional_information",
                (!additional.is_empty()).then_some(additional),
            )?;
            item.set_item("multi_modal_data", py.None())?;
            item.set_item("mm_processor_kwargs", py.None())?;
            result.append(item)?;
        }
        Ok(result)
    }
}
