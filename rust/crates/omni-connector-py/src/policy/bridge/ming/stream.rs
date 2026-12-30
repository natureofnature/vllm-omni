// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Text-only thinker outputs carry no intermediate tensor. Decode just
//! their new IDs and expose a one-token scheduler placeholder per fragment.

use super::{
    frontend::{Feed, Frontend, Tools},
    *,
};
use crate::policy::{
    ops::{additional, long_tensor, packet, unflatten, Torch},
    Config, Payload, StagePolicy, Step,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::types::{PyBool, PyInt};
use std::collections::HashMap;
struct Policy {
    tools: Tools,
    torch: Py<PyModule>,
    model: Py<PyAny>,
    tokenizer: Option<Py<PyAny>>,
    detokenize: Py<PyAny>,
    streams: HashMap<String, Stream>,
}

struct Stream {
    frontend: Frontend,
    seen: usize,
    window: Option<Py<PyList>>,
    prefix: usize,
    read: usize,
    voice: Option<Py<PyDict>>,
}

impl Stream {
    fn new(frontend: Frontend) -> Self {
        Self {
            frontend,
            seen: 0,
            window: None,
            prefix: 0,
            read: 0,
            voice: None,
        }
    }
    fn fork(&self, py: Python<'_>, counts: &mut Metrics) -> PyResult<Self> {
        Ok(Self {
            frontend: self.frontend.fork(py, counts)?,
            seen: self.seen,
            window: self.window.as_ref().map(|v| v.clone_ref(py)),
            prefix: self.prefix,
            read: self.read,
            voice: self.voice.as_ref().map(|v| v.clone_ref(py)),
        })
    }

    fn decode<'py>(
        &mut self,
        feed: &mut Feed<'_, 'py>,
        detokenize: &Bound<'py, PyAny>,
        tokenizer: &Bound<'py, PyAny>,
        ids: &[i64],
    ) -> PyResult<String> {
        let mut text = String::new();
        for &id in ids {
            let window = self.window.as_ref().map(|v| v.bind(feed.py));
            // vLLM detokenize_incrementally consumes only the newest ID
            // after initialization. It reads prev_tokens[min(prefix,read):].
            let result = feed.counts.measure(Tool::Decode, || {
                detokenize.call1((tokenizer, vec![id], window, self.prefix, self.read, true))
            })?;
            let (new, delta, prefix, read) =
                result.extract::<(Bound<'py, PyList>, String, usize, usize)>()?;
            let len = window.map_or(0, |v| v.len());
            let discard = prefix.min(read).min(len);
            self.window = Some(if let Some(tokens) = window {
                let keep = tokens.get_slice(discard, len);
                keep.call_method1("extend", (new,))?;
                keep.unbind()
            } else {
                new.unbind()
            });
            self.prefix = prefix - discard;
            self.read = read - discard;
            self.seen += 1;
            text.push_str(&delta);
        }
        Ok(text)
    }

    fn emit<'py>(
        &mut self,
        torch: Torch<'_, 'py>,
        raw: &Bound<'py, PyAny>,
        fragments: Vec<String>,
        counts: &mut Metrics,
        finished: bool,
    ) -> PyResult<Payload<'py>> {
        if fragments.is_empty() && !finished {
            return Ok(None);
        }
        let py = raw.py();
        let text = fragments.concat();
        let info = if let Some(saved) = &self.voice {
            saved.bind(py).copy()?
        } else {
            let info = voice::condition(&text, &controls(raw)?, Some(counts))?;
            if !fragments.is_empty() && !finished {
                self.voice = Some(info.copy()?.unbind());
            }
            info
        };
        info.set_item("text", text)?;
        let count = usize::from(!fragments.is_empty());
        info.set_item("ming_text_fragments", fragments)?;
        let meta = PyDict::new(py);
        meta.set_item("finished", torch.flag(finished)?)?;
        meta.set_item("replace_runtime_additional_information", true)?;
        let output = packet(long_tensor(torch, "zeros", count)?, &meta)?;
        output.set_item("additional_information", info)?;
        Ok(Some(output))
    }
}

// Voice controls are needed only on the first emitted fragment. Unpack
// tensors through the same checked primitive as native SHM and KV codecs.
fn controls<'py>(raw: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = raw.py();
    let info = if raw.is_none() {
        PyDict::new(py)
    } else if let Ok(dict) = raw.cast::<PyDict>() {
        dict.clone()
    } else {
        let flat = PyDict::new(py);
        for key in raw.getattr("entries")?.try_iter()? {
            let key = key?.extract::<String>()?;
            let value = additional(raw, &key)?;
            if !value.is_none() {
                flat.set_item(key, value)?;
            }
        }
        unflatten(&flat)?
    };
    if info.contains("additional_information")? {
        return super::controls(py, Some(&info));
    }
    Ok(info.into_any())
}

fn options(raw: &Bound<'_, PyAny>) -> PyResult<(i64, bool)> {
    let value = |name| -> PyResult<Option<Bound<'_, PyAny>>> {
        if let Ok(dict) = raw.cast::<PyDict>() {
            return dict.get_item(name);
        }
        let value = additional(raw, name)?;
        Ok((!value.is_none()).then_some(value))
    };
    let max = match value("max_text_length")? {
        Some(v) => raw.py().get_type::<PyInt>().call1((v,))?.extract::<i64>()?,
        None => 50,
    };
    let scrub = match value("scrub_markup")? {
        Some(v) if v.is_instance_of::<PyBool>() => v.is_truthy()?,
        Some(_) => return Err(PyValueError::new_err("scrub_markup must be a boolean")),
        None => true,
    };
    Ok((max, scrub))
}

fn shrank() -> PyErr {
    PyRuntimeError::new_err("Ming3 thinker token history shrank within a text stream")
}

pub(in crate::policy) fn stream(_: &str, config: Config<'_, '_>) -> PyResult<Box<dyn StagePolicy>> {
    let py = config.model.py();
    Ok(Box::new(Policy {
        tools: Tools::load(py)?,
        torch: py.import("torch")?.unbind(),
        model: config.model.clone().unbind(),
        tokenizer: None,
        detokenize: py
            .import("vllm.tokenizers.detokenizer_utils")?
            .getattr("detokenize_incrementally")?
            .unbind(),
        streams: HashMap::new(),
    }))
}

impl StagePolicy for Policy {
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
        let stream = step
            .request
            .getattr("external_req_id")?
            .extract::<String>()?;
        let raw = attr(step.request, "additional_information")?;
        let (max, scrub) = options(&raw)?;
        let mut feed = Feed {
            py,
            tools: &self.tools,
            counts: &mut step.counts.ming,
        };
        // The live pump never retries a build: it retries the encoded packet,
        // and poisons the epoch on any failed step. Take its exclusive state
        // while preparing a successor. A replay can retry after an exception.
        if let Some(prev) = self.streams.get(&stream) {
            if prev.frontend.max as i64 != max || prev.frontend.scrub() != scrub {
                return Err(PyValueError::new_err(
                    "max_text_length and scrub_markup cannot change within a Ming text stream",
                ));
            }
        }
        let prior = if step.history.is_some() {
            self.streams.remove(&stream)
        } else {
            self.streams
                .get(&stream)
                .map(|prev| prev.fork(py, feed.counts))
                .transpose()?
        };
        let mut staged = match prior {
            Some(state) => state,
            None if max <= 0 => return Err(PyValueError::new_err("max_length must be positive")),
            None => Stream::new(Frontend::new(&mut feed, max as usize, scrub)?),
        };
        let replay;
        let ids = if let Some(history) = step.history {
            history.get(staged.seen..).ok_or_else(shrank)?
        } else {
            let prompt = step.request.getattr("prompt_token_ids")?.len()?;
            let all = step.request.getattr("all_token_ids")?;
            let offset = prompt.checked_add(staged.seen).ok_or_else(shrank)?;
            let size = all.len()?;
            if size < offset {
                return Err(shrank());
            }
            replay = all
                .get_item(pyo3::types::PySlice::new(
                    py,
                    offset as isize,
                    size as isize,
                    1,
                ))?
                .extract::<Vec<i64>>()?;
            &replay
        };
        let tokenizer = match &self.tokenizer {
            Some(v) => v.bind(py),
            None => {
                let tokenizer = feed.counts.measure(Tool::Tokenizer, || {
                    py.import("vllm.tokenizers")?
                        .getattr("cached_tokenizer_from_config")?
                        .call1((&self.model,))
                })?;
                if tokenizer.is_none() {
                    return Err(PyRuntimeError::new_err(
                        "Ming3 async chunk requires the thinker tokenizer",
                    ));
                }
                self.tokenizer.insert(tokenizer.unbind()).bind(py)
            }
        };
        let text = staged.decode(&mut feed, self.detokenize.bind(py), tokenizer, ids)?;
        let fragments = staged.frontend.feed(&mut feed, text, step.finished)?;
        let result = staged.emit(
            Torch(self.torch.bind(py)),
            &raw,
            fragments,
            feed.counts,
            step.finished,
        )?;
        if step.finished {
            self.clear(&stream);
        } else {
            self.streams.insert(stream, staged);
        }
        Ok(result)
    }
}
