// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Miso emits one RVQ frame at a time. Mimi reads a codebook-major
//! window with a fixed overlap. Silence rows do not advance that window.
use super::*;

struct Miso {
    torch: Py<PyModule>,
    widths: Option<(usize, usize)>,
    windows: HashMap<String, Window>,
}

pub(in crate::policy) fn miso_stream(
    _: &str,
    config: Config<'_, '_>,
) -> PyResult<Box<dyn StagePolicy>> {
    Ok(Box::new(Miso {
        torch: config.extra.py().import("torch")?.unbind(),
        widths: Some((
            schedule::width(config.extra, "codec_chunk_frames", 25)?,
            setting(config.extra, "codec_left_context_frames", 25)?,
        )),
        windows: HashMap::new(),
    }))
}

pub(in crate::policy) fn miso_full(
    _: &str,
    config: Config<'_, '_>,
) -> PyResult<Box<dyn StagePolicy>> {
    Ok(Box::new(Miso {
        torch: config.extra.py().import("torch")?.unbind(),
        widths: None,
        windows: HashMap::new(),
    }))
}

fn frame<'py>(
    torch: Torch<'_, 'py>,
    output: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    if !output.is_instance_of::<PyDict>() {
        return Ok(None);
    }
    let audio = field(output, "codes", "audio")?;
    let row = if let Ok(items) = audio.cast::<PyList>() {
        let mut last = None;
        for item in items.iter().rev() {
            if torch.is_tensor(&item)? && numel(&item)? > 0 {
                last = Some(item);
                break;
            }
        }
        let Some(last) = last else { return Ok(None) };
        last
    } else if torch.is_tensor(&audio)? && numel(&audio)? > 0 {
        match audio.getattr("ndim")?.extract::<usize>()? {
            1 => audio,
            2 => audio.get_item(-1)?,
            _ => return Ok(None),
        }
    } else {
        return Ok(None);
    };
    if !row.call_method0("any")?.is_truthy()? {
        return Ok(None);
    }
    // The runner may reuse a CPU staging row before this chunk fills.
    let options = PyDict::new(row.py());
    options.set_item("device", "cpu")?;
    options.set_item("dtype", torch.0.getattr("long")?)?;
    options.set_item("copy", true)?;
    Ok(Some(
        row.call_method0("detach")?
            .call_method("to", (), Some(&options))?
            .call_method0("flatten")?,
    ))
}

impl StagePolicy for Miso {
    fn build<'py>(&mut self, step: Step<'_, 'py>) -> PyResult<Payload<'py>> {
        let id = step
            .request
            .getattr("external_req_id")?
            .extract::<String>()?;
        let torch = Torch(self.torch.bind(step.output.py()));
        let done = step.finished
            || (step.history.is_none() && step.request.call_method0("is_finished")?.is_truthy()?);
        // The named full hook receives a final flush call, while streaming
        // may include the last data frame in that same call.
        if self.widths.is_some() || !done {
            if let Some(row) = frame(torch, step.output)? {
                self.windows.entry(id.clone()).or_default().push(row);
            }
        }
        let Some(window) = self
            .windows
            .get_mut(&id)
            .filter(|window| window.pending() > 0)
        else {
            if !done {
                return Ok(None);
            }
            self.windows.remove(&id);
            return Ok(Some(packet(
                long_tensor(torch, "empty", 0)?,
                &meta(torch, true)?,
            )?));
        };
        let pending = window.pending();
        if !done && self.widths.is_none_or(|(chunk, _)| pending < chunk) {
            return Ok(None);
        }
        let info = meta(torch, done)?;
        let overlap = self.widths.map_or(0, |(_, left)| left);
        let context = window.sent.min(overlap);
        let codes = window
            .stack(torch, context, pending, false)?
            .call_method0("flatten")?;
        if let Some((chunk, _)) = self.widths {
            info.set_item("left_context_size", context)?;
            info.set_item("codec_chunk_frames", chunk)?;
            info.set_item("codec_left_context_frames", overlap)?;
            info.set_item("code_flat_numel", numel(&codes)?)?;
        }
        let result = packet(codes, &info)?;
        if done {
            self.windows.remove(&id);
        } else {
            window.advance(pending, overlap, false);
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

pub(in crate::policy) fn miso_input() -> Box<dyn InputTransform> {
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
        let out = PyList::empty(py);
        for row in sources.try_iter()? {
            if attr(&row?, "finished")?.is_truthy()? {
                let item = placeholder(py, 1)?;
                item.set_item("additional_information", PyDict::new(py))?;
                out.append(item)?;
            }
        }
        Ok(out)
    }
}
