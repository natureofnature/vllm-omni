// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! MiniMax Music 3 forwards a whole span of conditioning per emission.
//! The global origin is significant: dropping or repeating a window breaks
//! the acoustic decoder's overlap history.

use super::*;
use pyo3::types::{PyBool, PyInt};

#[derive(Clone, Copy)]
pub(crate) struct AcousticWindows {
    pub hop: std::num::NonZeroUsize,
    pub features: usize,
    pub codebooks: usize,
}

impl AcousticWindows {
    pub fn read(py: Python<'_>) -> PyResult<Self> {
        // The same checkpoint constants size the engine prompt, model
        // windows, wire validation and the latent-only scheduling fallback.
        let module = py.import("vllm_omni.model_executor.models.minimax_music3.constants")?;
        Ok(Self {
            hop: module.getattr("AR_CHUNK_HOP_FRAMES")?.extract()?,
            features: module.getattr("AR_HIDDEN_SIZE")?.extract()?,
            codebooks: module.getattr("NUM_CODEBOOKS")?.extract()?,
        })
    }
}

const UNCOND: &str = "__cfg_uncond";

struct Span<'py> {
    latent: Bound<'py, PyAny>,
    codes: Option<Bound<'py, PyAny>>,
    frames: usize,
}

impl<'py> Span<'py> {
    fn read(
        torch: Torch<'_, 'py>,
        data: &Bound<'py, PyAny>,
        windows: AcousticWindows,
    ) -> PyResult<Option<Self>> {
        let mut latent = get(data, "latent")?;
        if !torch.is_tensor(&latent)? {
            latent = field(data, "hidden_states", "output")?;
        }
        let latent = if !torch.is_tensor(&latent)? || numel(&latent)? == 0 {
            None
        } else {
            let shape = latent.getattr("shape")?.extract::<Vec<usize>>()?;
            let (frames, features) = match shape.as_slice() {
                [1, n, w] => {
                    latent = latent.get_item(0)?;
                    (*n, *w)
                }
                [_, _, _] => {
                    return Err(PyValueError::new_err(
                        "MiniMax Music 3 window latent must have a singleton batch dim",
                    ))
                }
                [n, w] => (*n, *w),
                _ => {
                    return Err(PyValueError::new_err(
                        "MiniMax Music 3 window latent must be rank 2 or 3",
                    ))
                }
            };
            if features != windows.features {
                return Err(PyValueError::new_err(format!(
                    "MiniMax Music 3 window latent has {features} features; expected {}",
                    windows.features
                )));
            }
            Some((latent, frames))
        };
        let mut codes = field(data, "codes", "audio")?;
        let codes = if !torch.is_tensor(&codes)? || numel(&codes)? == 0 {
            None
        } else {
            let width = windows.codebooks;
            let shape = codes.getattr("shape")?.extract::<Vec<usize>>()?;
            match shape.as_slice() {
                [length] if length % width == 0 => {
                    codes = codes.call_method1("reshape", (-1, width))?;
                }
                [_] => {
                    return Err(PyValueError::new_err(format!(
                        "MiniMax Music 3 flat codes need a multiple of {width} codebooks"
                    )))
                }
                [_, n] if *n == width => {}
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "MiniMax Music 3 codes must be [T, {width}]"
                    )))
                }
            }
            Some(codes.call_method0("long")?)
        };
        Ok(latent.map(|(latent, frames)| Self {
            latent,
            codes,
            frames,
        }))
    }

    fn payload(
        &self,
        torch: Torch<'_, 'py>,
        metadata: &Bound<'py, PyDict>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let py = metadata.py();
        let out = if let Some(codes) = &self.codes {
            packet(
                codes.call_method0("detach")?.call_method0("contiguous")?,
                metadata,
            )?
        } else {
            let data = PyDict::new(py);
            data.set_item("meta", metadata)?;
            data
        };
        let dtype = torch.0.getattr("bfloat16")?;
        let latent = self
            .latent
            .call_method0("detach")?
            .call_method1("to", (dtype,))?
            .call_method0("contiguous")?;
        out.set_item("latent", latent)?;
        Ok(out)
    }
}

fn metadata<'py>(
    torch: Torch<'_, 'py>,
    request_id: &Bound<'py, PyAny>,
    seq: usize,
    terminal: bool,
    streaming: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let value = PyDict::new(request_id.py());
    value.set_item("chunk_seq", seq)?;
    value.set_item("last_chunk", terminal)?;
    let flag = torch.flag(terminal)?;
    value.set_item("stream_finished", &flag)?;
    if streaming {
        value.set_item("finished", &flag)?;
    }
    value.set_item("req_id", PyList::new(request_id.py(), [request_id])?)?;
    Ok(value)
}

fn seed<'py>(
    torch: Torch<'_, 'py>,
    data: &Bound<'py, PyAny>,
    request: Option<&Bound<'py, PyAny>>,
    meta: &Bound<'py, PyDict>,
) -> PyResult<()> {
    let value = field(data, "meta", "audio_seed")?;
    if value.is_instance_of::<PyInt>() {
        meta.set_item("audio_seed", value)?;
    } else if let Some(request) = request {
        let seed = attr(&attr(request, "sampling_params")?, "seed")?;
        if seed.is_instance_of::<PyInt>() {
            meta.set_item("audio_seed", seed.call_method0("__int__")?)?;
        }
    } else if torch.is_tensor(&value)? && numel(&value)? == 1 {
        meta.set_item(
            "audio_seed",
            value.call_method0("item")?.call_method0("__int__")?,
        )?;
    }
    Ok(())
}

#[derive(Default)]
struct Sequence {
    count: usize,
    terminal: bool,
}

struct Stream {
    torch: Py<PyModule>,
    windows: AcousticWindows,
    audio_end: i64,
    sequences: HashMap<String, Sequence>,
}

pub(in crate::policy) fn music3_stream(
    _: &str,
    config: Config<'_, '_>,
) -> PyResult<Box<dyn StagePolicy>> {
    Ok(Box::new(Stream {
        torch: config.extra.py().import("torch")?.unbind(),
        windows: AcousticWindows::read(config.extra.py())?,
        audio_end: config
            .extra
            .py()
            .import("vllm_omni.model_executor.models.minimax_music3.prompt")?
            .getattr("SPECIAL_TOKEN_IDS")?
            .get_item("<|audio_end|>")?
            .extract()?,
        sequences: HashMap::new(),
    }))
}

impl StagePolicy for Stream {
    fn clear(&mut self, stream: &str) {
        self.sequences.remove(stream);
    }

    fn terminal_sent(&self, stream: &str) -> bool {
        self.sequences.get(stream).is_some_and(|seq| seq.terminal)
    }

    fn allows_segments(&self) -> bool {
        false
    }

    fn build<'py>(&mut self, step: Step<'_, 'py>) -> PyResult<Payload<'py>> {
        let py = step.request.py();
        let torch = Torch(self.torch.bind(py));
        let request_id = step.request.getattr("external_req_id")?;
        let id = request_id.extract::<String>()?;
        let finished = step.finished
            || (step.history.is_none() && step.request.call_method0("is_finished")?.is_truthy()?);
        let span = Span::read(torch, step.output, self.windows)?;
        let state = self.sequences.entry(id.clone()).or_default();
        if state.terminal {
            if let Some(span) = span {
                log(py,"error",&format!("MiniMax Music 3 talker emitted {} more frames for request {id} after the terminal span; dropping them",span.frames))?;
                step.counts.rejected_audio += 1;
            }
            return Ok(None);
        }
        let Some(span) = span else {
            if !finished {
                return Ok(None);
            }
            if state.count == 0 && !id.ends_with(UNCOND) {
                log(
                    py,
                    "error",
                    &format!("MiniMax Music 3 talker produced no audio for request {id}"),
                )?;
            }
            let out = PyDict::new(py);
            out.set_item(
                "meta",
                metadata(torch, &request_id, state.count, true, true)?,
            )?;
            state.terminal = true;
            return Ok(Some(out));
        };
        if let Some(codes) = &span.codes {
            let n = rows(codes)?;
            if n != span.frames {
                return Err(PyValueError::new_err(format!("MiniMax Music 3 span mismatch for request {id}: latent has {} frames but codes have {n}",span.frames)));
            }
        }
        let published = field(step.output, "meta", "last_chunk")?.is(PyBool::new(py, true));
        let terminal = finished || published;
        if published
            && !finished
            && !tokens(&attr(step.request, "sampled_token_ids")?)?.contains(&self.audio_end)
        {
            log(py,"warning",&format!("MiniMax Music 3 talker flagged a terminal span for request {id} while the engine still has the request running"))?;
        }
        let meta = metadata(torch, &request_id, state.count, terminal, true)?;
        let start = field(step.output, "meta", "num_processed_tokens")?;
        if start.is_instance_of::<PyInt>() {
            meta.set_item("num_processed_tokens", start.call_method0("__int__")?)?;
        } else {
            let fallback = state.count * self.windows.hop.get();
            if terminal && span.frames > self.windows.hop.get() {
                log(py,"warning",&format!("MiniMax Music 3 terminal span for request {id} carries {} frames but no meta.num_processed_tokens; derived start frame {fallback}",span.frames))?;
            }
            meta.set_item("num_processed_tokens", fallback)?;
        }
        meta.set_item("codec_chunk_frames", span.frames)?;
        seed(torch, step.output, Some(step.request), &meta)?;
        let out = span.payload(torch, &meta)?;
        state.count += 1;
        state.terminal = terminal;
        Ok(Some(out))
    }
}

struct Prompt;

pub(in crate::policy) fn music3_input() -> Box<dyn InputTransform> {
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
        let windows = AcousticWindows::read(py)?;
        let result = PyList::empty(py);
        for source in sources.try_iter()? {
            let source = source?;
            if !source.getattr("finished")?.is_truthy()? {
                continue;
            }
            let output = source.getattr("outputs")?.get_item(0)?;
            let data = attr(&output, "multimodal_output")?;
            let span = match Span::read(torch, &data, windows) {
                Ok(Some(span)) => span,
                Ok(None) => {
                    let id = source.getattr("request_id")?;
                    log(
                        py,
                        "error",
                        &format!("MiniMax Music 3 talker produced no audio for request {id}"),
                    )?;
                    result.append(placeholder(py, 0)?)?;
                    continue;
                }
                Err(err) if err.is_instance_of::<PyValueError>(py) => {
                    log(
                        py,
                        "warning",
                        &format!("Skipping malformed MiniMax Music 3 stage-0 output: {err}"),
                    )?;
                    result.append(placeholder(py, 0)?)?;
                    continue;
                }
                Err(err) => return Err(err),
            };
            let id = source.getattr("request_id")?;
            let meta = metadata(torch, &id, 0, true, false)?;
            meta.set_item("num_processed_tokens", 0)?;
            meta.set_item("codec_chunk_frames", span.frames)?;
            seed(torch, &data, None, &meta)?;
            let prompt = placeholder(py, span.frames.div_ceil(windows.hop.get()))?;
            prompt.set_item("additional_information", span.payload(torch, &meta)?)?;
            result.append(prompt)?;
        }
        Ok(result)
    }
}
