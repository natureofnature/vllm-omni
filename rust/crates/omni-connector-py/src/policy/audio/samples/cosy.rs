// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! CosyVoice3 consumes cumulative speech codes plus an absolute token offset.
//! The flow runner releases its slot between calls, so every chunk repeats
//! the request's unpadded conditioning, including an empty terminal marker.

use super::*;
use pyo3::types::PyInt;
use std::collections::hash_map::Entry;

const FIELDS: &[&str] = &[
    "speech_token",
    "speech_feat",
    "embedding",
    "speech_token_len",
];
const SNAPSHOTS: &[&str] = &[
    "embed.speech_token",
    "embed.speech_feat",
    "embed.embedding",
    "embed.speech_token_len",
];

fn tensor<'py>(torch: Torch<'_, 'py>, v: Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
    let value = if v.is_instance_of::<PyList>() {
        if v.is_empty()? {
            return Ok(None);
        }
        v.get_item(0)?
    } else {
        v
    };
    if torch.is_tensor(&value)? {
        Ok(Some(cpu(&value)?))
    } else {
        Ok(None)
    }
}

fn width(t: &Bound<'_, PyAny>) -> PyResult<usize> {
    if t.getattr("ndim")?.extract::<usize>()? < 2 {
        return Ok(0);
    }
    t.call_method1("size", (1,))?.extract()
}

fn token_length(length: &Bound<'_, PyAny>) -> PyResult<usize> {
    if numel(length)? == 0 {
        return Ok(0);
    }
    let item = length
        .call_method1("reshape", (-1,))?
        .get_item(0)?
        .call_method0("item")?;
    let converted = item.py().get_type::<PyInt>().call1((item,))?;
    Ok(converted.extract::<i64>()?.max(0) as usize)
}

fn unpad(voice: &Bound<'_, PyDict>, length: Option<Bound<'_, PyAny>>) -> PyResult<usize> {
    let Some(speech) = voice.get_item("speech_token")? else {
        return Ok(0);
    };
    let padded = width(&speech)?;
    let Some(length) = length else {
        return Ok(padded);
    };
    let declared = match token_length(&length) {
        Ok(n) => n,
        Err(error)
            if error.is_instance_of::<PyRuntimeError>(length.py())
                || error.is_instance_of::<PyValueError>(length.py())
                || error.is_instance_of::<pyo3::exceptions::PyIndexError>(length.py()) =>
        {
            0
        }
        Err(error) => return Err(error),
    };
    if declared == 0 || speech.getattr("ndim")?.extract::<usize>()? < 2 {
        return Ok(padded);
    }
    // A positive declared length may clip to zero on a rank-two empty
    // reference. Crop the paired mel tensor to the same zero width.
    let actual = declared.min(padded);
    voice.set_item(
        "speech_token",
        speech.call_method1("narrow", (1, 0, actual))?,
    )?;
    if let Some(feat) = voice.get_item("speech_feat")? {
        if feat.getattr("ndim")?.extract::<usize>()? >= 2 {
            let limit = width(&feat)?.min(actual.saturating_mul(2));
            voice.set_item("speech_feat", feat.call_method1("narrow", (1, 0, limit))?)?;
        }
    }
    Ok(actual)
}

struct Schedule {
    chunk: usize,
    lookahead: usize,
    vocab: i64,
    maximum: usize,
    scale: usize,
}

struct Context {
    voice: Py<PyDict>,
    seen: usize,
    valid: usize,
    sent: usize,
    hop: usize,
    pad: usize,
    closed: bool,
}

impl Context {
    fn start(torch: Torch<'_, '_>, step: &Step<'_, '_>, chunk: usize) -> PyResult<Self> {
        let py = step.request.py();
        let info = attr(step.request, "additional_information")?;
        let voice = PyDict::new(py);
        // An absent group is empty. The compatibility fallback to top-level
        // tensors applies only when an explicit embed group is not a mapping.
        let source = if step.output.hasattr("get")? {
            let embedded = step
                .output
                .call_method1("get", ("embed", PyDict::new(py)))?;
            if embedded.hasattr("get")? {
                embedded
            } else {
                step.output.clone()
            }
        } else {
            py.None().into_bound(py)
        };
        let mut length = None;
        for &name in FIELDS {
            let from_request = if info.is_instance_of::<PyDict>() {
                get(&get(&info, "embed")?, name)?
            } else {
                additional(&info, &format!("embed.{name}"))?
            };
            let value = match tensor(torch, from_request)? {
                Some(value) => Some(value),
                None => tensor(torch, get(&source, name)?)?,
            };
            if name == "speech_token_len" {
                length = value;
            } else if let Some(value) = value {
                voice.set_item(name, value)?;
            }
        }
        let count = unpad(&voice, length)?;
        // Do not retain a view into a larger producer or batch snapshot.
        for (key, value) in voice.iter() {
            voice.set_item(key, value.call_method0("clone")?)?;
        }
        let pad = (chunk - count % chunk) % chunk;
        Ok(Self {
            voice: voice.unbind(),
            seen: 0,
            valid: 0,
            sent: 0,
            hop: chunk,
            pad,
            closed: false,
        })
    }

    fn next<'py>(
        &mut self,
        torch: Torch<'_, 'py>,
        cfg: &Schedule,
        stream: &str,
        prefix: &[i64],
        last: bool,
    ) -> PyResult<Payload<'py>> {
        if self.closed {
            return Ok(None);
        }
        let accepted = |value: &&i64| (0..cfg.vocab).contains(value);
        let delta = prefix.get(self.seen..).ok_or_else(|| {
            PyRuntimeError::new_err("CosyVoice3 sampled prefix shrank before cleanup")
        })?;
        self.valid += delta.iter().filter(accepted).count();
        self.seen = prefix.len();
        let hop = self
            .hop
            .saturating_add(if self.sent == 0 { self.pad } else { 0 });
        let required = self.sent.saturating_add(hop).saturating_add(cfg.lookahead);
        if !last && self.valid < required {
            return Ok(None);
        }
        let end = if last { self.valid } else { required };
        let info = meta(torch, last)?;
        let ids = if end == self.sent {
            Vec::new()
        } else {
            info.set_item("stream_finished", torch.flag(last)?)?;
            info.set_item("req_id", [stream])?;
            info.set_item("left_context_size", self.sent)?;
            // The pump already retains the entire prefix; do not store a
            // second copy of it between calls. Materialize at emission only.
            prefix.iter().filter(accepted).take(end).copied().collect()
        };
        let result = packet(audio(torch, ids)?, &info)?;
        let voice = self.voice.bind(torch.0.py());
        if !voice.is_empty() {
            result.set_item("embed", voice.copy()?)?;
        }
        self.closed = last;
        if !last {
            self.sent += hop;
            self.hop = self.hop.saturating_mul(cfg.scale).min(cfg.maximum);
        }
        Ok(Some(result))
    }
}

struct Stream {
    torch: Py<PyModule>,
    cfg: Schedule,
    requests: HashMap<String, Context>,
}

pub(in crate::policy) fn cosy_stream(_: &str, c: Config<'_, '_>) -> PyResult<Box<dyn StagePolicy>> {
    let chunk = setting(c.extra, "codec_chunk_frames", 25)?;
    let maximum = setting(c.extra, "codec_max_chunk_frames", chunk.saturating_mul(4))?;
    let lookahead = setting(c.extra, "codec_pre_lookahead_frames", 3)?;
    let vocab = setting(c.extra, "codec_vocab_size", 6561)?;
    let scale = setting(c.extra, "codec_stream_scale_factor", 2)?;
    if chunk == 0 || maximum == 0 || scale == 0 || vocab == 0 || vocab > i64::MAX as usize {
        return Err(PyValueError::new_err(
            "invalid CosyVoice3 codec configuration",
        ));
    }
    Ok(Box::new(Stream {
        torch: c.model.py().import("torch")?.unbind(),
        cfg: Schedule {
            chunk,
            lookahead,
            vocab: vocab as i64,
            maximum: maximum.max(chunk),
            scale,
        },
        requests: HashMap::new(),
    }))
}

impl StagePolicy for Stream {
    fn consumes_tokens(&self) -> bool {
        true
    }
    fn allows_segments(&self) -> bool {
        false
    }
    fn clear(&mut self, stream: &str) {
        self.requests.remove(stream);
    }

    fn build<'py>(&mut self, step: Step<'_, 'py>) -> PyResult<Payload<'py>> {
        let stream = step
            .request
            .getattr("external_req_id")?
            .extract::<String>()?;
        let torch = Torch(self.torch.bind(step.request.py()));
        let last = finished(&step)?;
        let prefix = token_prefix(&step)?;
        let context = match self.requests.entry(stream.clone()) {
            Entry::Occupied(value) => value.into_mut(),
            Entry::Vacant(value) => value.insert(Context::start(torch, &step, self.cfg.chunk)?),
        };
        context.next(torch, &self.cfg, &stream, &prefix, last)
    }
}

struct Full(Py<PyModule>);

pub(in crate::policy) fn cosy_full(_: &str, c: Config<'_, '_>) -> PyResult<Box<dyn StagePolicy>> {
    Ok(Box::new(Full(c.model.py().import("torch")?.unbind())))
}

impl StagePolicy for Full {
    fn replace_keys(&self) -> &'static [&'static str] {
        SNAPSHOTS
    }
    fn allows_segments(&self) -> bool {
        false
    }

    fn build<'py>(&mut self, step: Step<'_, 'py>) -> PyResult<Payload<'py>> {
        let py = step.output.py();
        let torch = Torch(self.0.bind(py));
        let embed = PyDict::new(py);
        for &key in FIELDS {
            let value = field(step.output, "embed", key)?;
            if torch.is_tensor(&value)? && numel(&value)? > 0 {
                embed.set_item(key, value)?;
            }
        }
        if embed.is_empty() {
            let stream = attr(step.request, "external_req_id")?.str()?;
            let _ = log(
                py,
                "warning",
                &format!("CosyVoice3 full payload has no conditioning for request {stream}"),
            );
            return Ok(None);
        }
        let packet = PyDict::new(py);
        packet.set_item("meta", meta(torch, true)?)?;
        packet.set_item("embed", embed)?;
        Ok(Some(packet))
    }
}

struct Prompt;

pub(in crate::policy) fn cosy_input() -> Box<dyn InputTransform> {
    Box::new(Prompt)
}

fn history(value: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
    let inner = attr(value, "_x")?;
    tokens(if inner.is_none() { value } else { &inner })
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
        for item in sources.try_iter()? {
            let source = item?;
            if !source.getattr("finished")?.is_truthy()? {
                continue;
            }
            let output = source.getattr("outputs")?.get_item(0)?;
            let prefix = history(&source.getattr("prompt_token_ids")?)?;
            let all = history(&output.getattr("cumulative_token_ids")?)?;
            let generated = all.strip_prefix(prefix.as_slice()).unwrap_or(&all);
            let data = output.getattr("multimodal_output")?;
            if data.is_none() {
                return Err(PyRuntimeError::new_err(format!(
                    "Missing multimodal_output for request {}",
                    source.getattr("request_id")?
                )));
            }
            let mut speech = get(&data, "speech_token")?;
            if speech.is_none() {
                speech = get(&get(&data, "embed")?, "speech_token")?;
            }
            let speech = if speech.is_none() {
                Vec::new()
            } else {
                crate::receiver::prompt_ids(&speech)?
            };
            let ids = generated
                .strip_prefix(speech.as_slice())
                .unwrap_or(generated);
            let extra = py.get_type::<PyDict>().call1((data,))?;
            let context = match extra.call_method1("get", ("ids",))? {
                value if value.is_none() => PyDict::new(py),
                value => value.cast::<PyDict>()?.copy()?,
            };
            context.set_item("prompt", prefix)?;
            extra.set_item("ids", context)?;
            let prompt = placeholder(py, 0)?;
            prompt.set_item("prompt_token_ids", PyList::new(py, ids)?)?;
            prompt.set_item("additional_information", extra)?;
            result.append(prompt)?;
        }
        Ok(result)
    }
}
