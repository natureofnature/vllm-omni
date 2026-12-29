// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Audex derives codec frames exclusively from sampled AR token IDs.
//! A streaming decoder needs a nonempty final forward for lookahead.

use super::*;
use std::collections::VecDeque;

#[derive(Default)]
struct Speech {
    seen: usize,
    pending: VecDeque<i64>,
    emitted: bool,
    closed: bool,
}

enum Mode {
    Speech,
    XCodec,
    Stream {
        initial: usize,
        steady: usize,
        streams: HashMap<String, Speech>,
    },
}

struct Audex {
    mode: Mode,
    torch: Py<PyModule>,
    offset: i64,
    end: i64,
}

fn configure(config: Config<'_, '_>, mode: Mode) -> PyResult<Box<dyn StagePolicy>> {
    let c = config.extra;
    let (offset, size) = if matches!(mode, Mode::XCodec) {
        (
            setting(c, "audiocodec_token_offset", 196613)?,
            setting(c, "audiocodec_vocab_size", 8192)?,
        )
    } else {
        (
            setting(c, "codec_token_offset", 131077)?,
            setting(c, "codec_vocab_size", 65536)?,
        )
    };
    let end = size
        .checked_add(offset)
        .and_then(|v| i64::try_from(v).ok())
        .ok_or_else(|| PyValueError::new_err("Audex codec token interval overflow"))?;
    Ok(Box::new(Audex {
        mode,
        torch: c.py().import("torch")?.unbind(),
        offset: offset as i64,
        end,
    }))
}

pub(in crate::policy) fn audex_full(
    _: &str,
    config: Config<'_, '_>,
) -> PyResult<Box<dyn StagePolicy>> {
    configure(config, Mode::Speech)
}

pub(in crate::policy) fn xcodec(_: &str, config: Config<'_, '_>) -> PyResult<Box<dyn StagePolicy>> {
    configure(config, Mode::XCodec)
}

pub(in crate::policy) fn audex_stream(
    _: &str,
    config: Config<'_, '_>,
) -> PyResult<Box<dyn StagePolicy>> {
    let steady = schedule::width(config.extra, "codec_chunk_frames", 25)?;
    let initial = schedule::width(config.extra, "initial_codec_chunk_frames", steady)?;
    configure(
        config,
        Mode::Stream {
            initial,
            steady,
            streams: HashMap::new(),
        },
    )
}

fn matrix<'py>(
    torch: Torch<'_, 'py>,
    values: Vec<i64>,
    width: usize,
) -> PyResult<Bound<'py, PyAny>> {
    if values.is_empty() {
        long_tensor(torch, "empty", 0)?.call_method1("reshape", (0, width))
    } else {
        torch
            .0
            .call_method1("tensor", (values,))?
            .call_method1("reshape", (-1, width))
    }
}

fn reject<'py>(
    torch: Torch<'_, 'py>,
    step: &mut Step<'_, 'py>,
    id: &str,
    width: usize,
    reason: &str,
) -> PyResult<Bound<'py, PyAny>> {
    step.counts.rejected_audio += 1;
    // Even a broken log handler must not suppress the terminal packet.
    let _ = log(
        torch.0.py(),
        "error",
        &format!(
            "Audex thinker produced {reason} for request {id}; sending empty terminal payload"
        ),
    );
    matrix(torch, vec![], width)
}

impl StagePolicy for Audex {
    fn consumes_tokens(&self) -> bool {
        true
    }

    // Audex declares no resumable speech pipeline. stream_finished is
    // irreversible for this decoder and must not mark a segment boundary.
    fn allows_segments(&self) -> bool {
        false
    }

    fn build<'py>(&mut self, mut step: Step<'_, 'py>) -> PyResult<Payload<'py>> {
        let py = step.request.py();
        let torch = Torch(self.torch.bind(py));
        let id = attr(step.request, "external_req_id")?
            .extract::<Option<String>>()?
            .or(attr(step.request, "request_id")?.extract()?)
            .unwrap_or_default();
        let ids = token_prefix(&step)?;
        let filter = |&v: &i64| {
            (self.offset..self.end)
                .contains(&v)
                .then(|| v - self.offset)
        };
        let info = meta(torch, true)?;
        info.set_item("req_id", [&id])?;
        let audio = match &mut self.mode {
            Mode::Speech => {
                let codes: Vec<_> = ids.iter().filter_map(filter).collect();
                if codes.is_empty() {
                    reject(torch, &mut step, &id, 1, "no codec tokens")?
                } else {
                    PyList::new(py, codes)?.into_any()
                }
            }
            Mode::XCodec => {
                let mut codes: Vec<_> = ids.iter().filter_map(filter).collect();
                // Preserve per-layer offsets. The decoder removes those
                // after checking the actual generated phase sequence.
                let empty = codes.is_empty();
                codes.truncate(codes.len() / 4 * 4);
                if codes.is_empty() {
                    reject(
                        torch,
                        &mut step,
                        &id,
                        4,
                        if empty {
                            "no codec tokens"
                        } else {
                            "fewer than one full RVQ frame"
                        },
                    )?
                } else if let Some((i, code)) = codes
                    .iter()
                    .enumerate()
                    .find(|(i, v)| **v / 1024 != (i % 4) as i64)
                {
                    reject(
                        torch,
                        &mut step,
                        &id,
                        4,
                        &format!("a phase-invalid RVQ stream at position {i} (codec {code})"),
                    )?
                } else {
                    matrix(torch, codes, 4)?
                }
            }
            Mode::Stream {
                initial,
                steady,
                streams,
            } => {
                let state = streams.entry(id.clone()).or_default();
                if state.closed {
                    return Ok(None);
                }
                state.pending.extend(
                    ids.get(state.seen..)
                        .unwrap_or_default()
                        .iter()
                        .filter_map(filter),
                );
                state.seen = ids.len();
                let finished = step.finished
                    || (step.request.hasattr("is_finished")?
                        && step.request.call_method0("is_finished")?.is_truthy()?);
                let target = if state.emitted { *steady } else { *initial };
                if !finished && state.pending.len() <= target {
                    return Ok(None);
                }
                let count = if finished {
                    state.pending.len()
                } else {
                    target
                };
                state.closed = finished;
                let flag = torch.flag(finished)?;
                info.set_item("finished", &flag)?;
                info.set_item("stream_finished", flag)?;
                if count == 0 {
                    if attr(step.request, "aborted")?.is_truthy()? {
                        return Ok(None);
                    }
                    reject(torch, &mut step, &id, 1, "no codec tokens")?
                } else {
                    state.emitted = true;
                    matrix(torch, state.pending.drain(..count).collect(), 1)?
                }
            }
        };
        Ok(Some(packet(audio, &info)?))
    }

    fn clear(&mut self, stream: &str) {
        if let Mode::Stream { streams, .. } = &mut self.mode {
            streams.remove(stream);
        }
    }
}

struct Prompt;

pub(in crate::policy) fn audex_input() -> Box<dyn InputTransform> {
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
        for entry in sources.try_iter()? {
            let source = entry?;
            if !source.getattr("finished")?.is_truthy()? {
                continue;
            }
            let prompt = tokens(&source.getattr("prompt_token_ids")?)?;
            let generated = tokens(
                &source
                    .getattr("outputs")?
                    .get_item(0)?
                    .getattr("cumulative_token_ids")?,
            )?;
            let item = PyDict::new(py);
            item.set_item(
                "prompt_token_ids",
                generated
                    .strip_prefix(prompt.as_slice())
                    .unwrap_or(&generated),
            )?;
            result.append(item)?;
        }
        Ok(result)
    }
}
