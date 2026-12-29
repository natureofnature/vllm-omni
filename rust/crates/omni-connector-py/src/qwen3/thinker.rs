// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Thinker -> Talker. Captured rows describe the previous step's sample;
//! explicitly sampled rows and verifier spans have different boundaries.
//! Keep these cases separate so a tool marker or final token is never replayed.

use super::*;

const TOOL_CALL: i64 = 151657;
const SPECIAL: [&str; 3] = ["tts_bos", "tts_eos", "tts_pad"];

struct MergeConfig {
    start: i64,
    user: i64,
    placeholders: [i64; 3],
}

pub(super) struct Config {
    accept: i64,
    native: bool,
    merge: Option<MergeConfig>,
}

impl Config {
    pub(super) fn read(model: &Bound<'_, PyAny>) -> PyResult<Self> {
        for key in ["hf_config", "_qwen3_omni_handoff_config"] {
            let hf = attr(model, key)?;
            let accept = attr(&attr(&hf, "talker_config")?, "accept_hidden_layer")?;
            if !accept.is_instance_of::<PyInt>() || accept.is_instance_of::<PyBool>() {
                continue;
            }
            let thinker = attr(&hf, "thinker_config")?;
            let merge = if thinker.is_none() {
                None
            } else {
                Some(MergeConfig {
                    start: hf.getattr("im_start_token_id")?.extract()?,
                    user: hf.getattr("user_token_id")?.extract()?,
                    placeholders: [
                        thinker.getattr("audio_token_id")?.extract()?,
                        thinker.getattr("image_token_id")?.extract()?,
                        thinker.getattr("video_token_id")?.extract()?,
                    ],
                })
            };
            return Ok(Self {
                accept: accept.extract()?,
                native: attr(model, "supports_native_mrv2_data_plane")?.is_truthy()?,
                merge,
            });
        }
        Err(PyValueError::new_err(
            "Qwen3-Omni Talker handoff config is missing talker_config with an integer accept_hidden_layer",
        ))
    }

    fn tool_only(&self, request: &Bound<'_, PyAny>) -> PyResult<bool> {
        if !self.native || attr(request, "resumable")?.is_truthy()? {
            return Ok(false);
        }
        let ids = attr(request, "output_token_ids")?;
        Ok(!ids.is_none() && !ids.is_empty()? && ids.get_item(0)?.eq(TOOL_CALL)?)
    }

    fn merge<'py>(
        &self,
        torch: Torch<'_, 'py>,
        embed: &Bound<'py, PyAny>,
        hidden: &Bound<'py, PyAny>,
        prompt: &[i64],
    ) -> PyResult<Bound<'py, PyAny>> {
        let cfg = self.merge.as_ref().ok_or_else(|| {
            PyValueError::new_err("Qwen3-Omni prompt merge requires thinker_config placeholder ids")
        })?;
        let count = rows(embed)?.min(rows(hidden)?).min(prompt.len());
        let mut user = false;
        let flags = prompt[..count]
            .iter()
            .enumerate()
            .map(|(i, &id)| {
                if id == cfg.start {
                    user = prompt.get(i + 1) == Some(&cfg.user);
                }
                user && cfg.placeholders.contains(&id)
            })
            .collect();
        let mask = torch.mask(flags, embed)?.call_method1("unsqueeze", (-1,))?;
        // Layer captures may alias the runner snapshot. Write a separate
        // output tensor, including the sampled tail past the prompt boundary.
        let merged = torch.0.call_method1("empty_like", (embed,))?;
        let end = count as isize;
        let kw = fields!(embed.py(), "out" => slice(&merged, 0, end)?);
        torch.0.call_method(
            "where",
            (mask, slice(hidden, 0, end)?, slice(embed, 0, end)?),
            Some(&kw),
        )?;
        if count < rows(embed)? {
            let tail = PySlice::new(embed.py(), end, isize::MAX, 1);
            merged.set_item(&tail, embed.get_item(&tail)?)?;
        }
        Ok(merged)
    }

    pub(super) fn full<'py>(
        &self,
        torch: Torch<'_, 'py>,
        output: &Bound<'py, PyAny>,
        request: &Bound<'py, PyAny>,
    ) -> PyResult<Payload<'py>> {
        let py = output.py();
        if self.tool_only(request)? {
            return skip(torch);
        }
        let mut capture = get(output, "hidden_states.layer_0")?;
        if !torch.is_tensor(&capture)? {
            capture = get(output, "hidden")?;
        }
        let hidden = get(output, &format!("hidden_states.layer_{}", self.accept))?;
        if !torch.is_tensor(&capture)? || !torch.is_tensor(&hidden)? {
            return Ok(None);
        }
        let prompt = token_ids(&attr(request, "prompt_token_ids")?)?;
        let mut all = token_ids(&attr(request, "all_token_ids")?)?;
        if all.is_empty() {
            all.extend_from_slice(&prompt);
            all.extend(token_ids(&attr(request, "output_token_ids")?)?);
        }
        if get(output, "meta.decode_span")?.is_truthy()? {
            capture = slice(&capture, 0, all.len() as isize)?;
        }
        if !all.is_empty() && (rows(&capture)? == 0 || rows(&hidden)? == 0) {
            return Ok(None);
        }
        let embed = fields!(py, "prefill" => cpu(&capture)?);
        // Unlike streaming structs, the full-path mapping retains None keys.
        for name in SPECIAL {
            embed.set_item(
                name,
                special(torch, &get(output, &format!("embed.{name}"))?)?,
            )?;
        }
        let packet = fields!(py,
            "embed" => embed,
            "hidden_states" => fields!(py, "output" => cpu(&hidden)?),
            "ids" => fields!(py, "all" => all, "prompt" => prompt),
            "meta" => fields!(py, "finished" => torch.flag(true)?)
        );
        Voice::read(request)?.apply(&packet)?;
        Ok(Some(packet))
    }
}

fn skip<'py>(torch: Torch<'_, 'py>) -> PyResult<Payload<'py>> {
    let py = torch.0.py();
    Ok(Some(fields!(py, "meta" => fields!(py,
        "finished" => torch.flag(true)?, "skip_generation" => true
    ))))
}

fn special<'py>(
    torch: Torch<'_, 'py>,
    value: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let v = if value.is_instance_of::<PyList>() && !value.is_empty()? {
        value.get_item(0)?
    } else {
        value.clone()
    };
    if torch.is_tensor(&v)? {
        Ok(Some(cpu(&v)?))
    } else {
        Ok(None)
    }
}

#[derive(Default)]
struct Voice {
    speaker: Option<String>,
    language: Option<Py<PyAny>>,
}

impl Voice {
    fn read(request: &Bound<'_, PyAny>) -> PyResult<Self> {
        let info = attr(request, "additional_information")?;
        if info.is_none() {
            return Ok(Self::default());
        }
        let entries = attr(&info, "entries")?;
        let field = |key| -> PyResult<Option<Bound<'_, PyAny>>> {
            let data = attr(&get(&entries, key)?, "list_data")?;
            Ok((data.is_instance_of::<PyList>() && !data.is_empty()?).then_some(data))
        };
        let speaker = match field("speaker")? {
            Some(list) => Some(
                list.get_item(0)?
                    .str()?
                    .to_string()
                    .to_lowercase()
                    .trim()
                    .to_owned(),
            ),
            None => None,
        };
        Ok(Self {
            speaker,
            language: field("language")?.map(Bound::unbind),
        })
    }

    fn apply(&self, packet: &Bound<'_, PyDict>) -> PyResult<()> {
        if let Some(name) = &self.speaker {
            packet.set_item("speaker", name)?;
        }
        if let Some(language) = &self.language {
            packet.set_item("language", language)?;
        }
        Ok(())
    }
}

struct Prefill {
    embed: Py<PyAny>,
    hidden: Py<PyAny>,
    tts: [Option<Py<PyAny>>; 3],
}

impl Prefill {
    fn new(step: &Step<'_, '_>, hidden: &Bound<'_, PyAny>, tts: bool) -> PyResult<Self> {
        let mut tokens = [None, None, None];
        if tts {
            for (i, key) in SPECIAL.iter().enumerate() {
                tokens[i] = special(step.torch, &get(&step.embed, key)?)?.map(Bound::unbind);
            }
        }
        Ok(Self {
            embed: cpu(&step.capture)?.unbind(),
            hidden: cpu(hidden)?.unbind(),
            tts: tokens,
        })
    }

    fn append(&mut self, torch: Torch<'_, '_>, other: &Self) -> PyResult<()> {
        let py = torch.0.py();
        let embed = torch.cat(self.embed.bind(py), other.embed.bind(py))?;
        let hidden = torch.cat(self.hidden.bind(py), other.hidden.bind(py))?;
        self.embed = embed.unbind();
        self.hidden = hidden.unbind();
        Ok(())
    }

    fn embeddings<'py>(&self, prefill: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
        let result = fields!(prefill.py(), "prefill" => prefill);
        for (key, t) in SPECIAL.iter().zip(&self.tts) {
            if let Some(v) = t {
                result.set_item(key, v)?;
            }
        }
        Ok(result)
    }
}

struct Streaming {
    saved: Prefill,
    all: Vec<i64>,
    prompt: Vec<i64>,
    voice: Voice,
}

#[derive(Default)]
struct State {
    held: Option<Prefill>,
    streaming: Option<Streaming>,
    sampled: bool,
    cut: bool,
}

pub(super) struct Thinker {
    config: Config,
    dflash: bool,
    projection_cache: bool,
    streams: HashMap<String, State>,
}

struct Step<'a, 'py> {
    torch: Torch<'a, 'py>,
    request: &'a Bound<'py, PyAny>,
    stream: &'a str,
    finished: bool,
    first: bool,
    resumable: bool,
    capture: Bound<'py, PyAny>,
    embed: Bound<'py, PyAny>,
    meta: Bound<'py, PyAny>,
}

fn layer<'py>(layers: &Bound<'py, PyAny>, index: i64) -> PyResult<Bound<'py, PyAny>> {
    if let Ok(dict) = layers.cast::<PyDict>() {
        if let Some(value) = dict.get_item(index)? {
            if !value.is_none() {
                return Ok(value);
            }
        }
    }
    get(layers, &index.to_string())
}

fn committed_ids<'py>(torch: Torch<'_, 'py>, value: &Bound<'py, PyAny>) -> PyResult<Vec<i64>> {
    let mut ids = if torch.is_tensor(value)? {
        cpu(value)?
            .call_method1("reshape", (-1,))?
            .call_method0("tolist")?
            .extract()?
    } else if value.is_none()
        || value.is_instance_of::<PyList>()
        || value.is_instance_of::<PyTuple>()
    {
        token_ids(value)?
    } else {
        vec![value.extract()?]
    };
    ids.retain(|&id| id >= 0);
    Ok(ids)
}

impl Thinker {
    pub(super) fn new(config: Config, dflash: bool, projection_cache: bool) -> Self {
        Self {
            config,
            dflash,
            projection_cache,
            streams: HashMap::new(),
        }
    }

    pub(super) fn clear(&mut self, stream: &str) {
        self.streams.remove(stream);
    }

    pub(super) fn discard_prefill(&mut self, stream: &str) {
        if let Some(state) = self.streams.get_mut(stream) {
            state.streaming = None;
        }
    }

    pub(super) fn build<'py>(
        &mut self,
        torch: Torch<'_, 'py>,
        output: &Bound<'py, PyAny>,
        request: &Bound<'py, PyAny>,
        finished: bool,
        index: usize,
        new_token_ids: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Payload<'py>> {
        let stream = request.getattr("external_req_id")?.extract::<String>()?;
        if index == 0 && self.config.tool_only(request)? {
            self.clear(&stream);
            return if finished { skip(torch) } else { Ok(None) };
        }
        if output.is_none() {
            return Ok(None);
        }
        let meta = get(output, "meta")?;
        let decode_span = get(&meta, "decode_span")?.is_truthy()?;
        let state = self.streams.entry(stream.clone()).or_default();
        if decode_span && state.cut {
            return Ok(None);
        }
        let mut committed = Vec::new();
        let mut delta = None;
        if decode_span {
            delta = new_token_ids
                .map(|ids| committed_ids(torch, ids))
                .transpose()?;
            let ids = get(&get(output, "ids")?, "output")?;
            committed = if ids.is_none() {
                delta.clone().unwrap_or_default()
            } else {
                committed_ids(torch, &ids)?
            };
            let count = get(&meta, "committed_token_count")?;
            if !count.is_none() && count.extract::<i64>()? != committed.len() as i64 {
                return Err(PyRuntimeError::new_err(format!(
                    "Committed token count mismatch for request {stream}: meta={count} ids={}",
                    committed.len()
                )));
            }
        }
        let layers = get(&get(output, "hidden_states")?, "layers")?;
        let capture = layer(&layers, 0)?;
        let hidden = layer(&layers, self.config.accept)?;
        if !torch.is_tensor(&capture)? || (committed.is_empty() && !torch.is_tensor(&hidden)?) {
            return Ok(None);
        }
        let step = Step {
            torch,
            request,
            stream: &stream,
            finished,
            first: index == 0,
            resumable: attr(request, "resumable")?.is_truthy()?,
            capture,
            embed: get(output, "embed")?,
            meta,
        };
        if self.dflash && step.resumable {
            if decode_span {
                return step.dflash_decode(state, committed, delta.as_deref().unwrap_or_default());
            }
            return step.dflash_prefill(state, &hidden);
        }
        if !committed.is_empty() {
            return step.span(state, committed, delta.as_deref());
        }
        if step.first {
            return step.prefill(&self.config, state, &hidden);
        }
        if step.resumable {
            return step.streaming(state, &hidden);
        }
        step.decode(state, self.projection_cache)
    }
}

impl<'py> Step<'_, 'py> {
    fn sampled_tool(&self) -> PyResult<bool> {
        let id = attr(self.request, "last_output_token_id")?;
        Ok(id.is_exact_instance_of::<PyInt>() && id.eq(TOOL_CALL)?)
    }

    fn reached_tool(&self) -> PyResult<bool> {
        let ids = attr(self.request, "output_token_ids")?;
        if !ids.is_none() && ids.contains(TOOL_CALL)? {
            return Ok(true);
        }
        self.sampled_tool()
    }

    fn final_token(&self) -> PyResult<Option<bool>> {
        let ids = attr(self.request, "output_token_ids")?;
        let count = attr(self.request, "output_token_count")?;
        let n = if !count.is_none() {
            count.extract::<usize>()?
        } else if !ids.is_none() {
            ids.len()?
        } else {
            0
        };
        let mut last = attr(self.request, "last_output_token_id")?;
        if last.is_none() && !ids.is_none() && !ids.is_empty()? {
            last = ids.get_item(-1)?;
        }
        if n == 0 || last.is_none() {
            return Ok(None);
        }
        let params = attr(self.request, "sampling_params")?;
        let mut stop = attr(&params, "all_stop_token_ids")?;
        if !stop.is_truthy()? {
            stop = attr(&params, "stop_token_ids")?;
        }
        let limit = attr(&params, "max_tokens")?;
        Ok(Some(
            (!stop.is_none() && stop.contains(&last)?) || (!limit.is_none() && limit.le(n)?),
        ))
    }

    fn sampled_row(&self) -> PyResult<Option<Bound<'py, PyAny>>> {
        let value = get(&self.embed, "sampled")?;
        if !self.resumable
            && self.torch.is_tensor(&value)?
            && value.getattr("ndim")?.extract::<usize>()? == 2
            && rows(&value)? == 1
            && self.final_token()? == Some(false)
        {
            return Ok(Some(cpu(&value)?));
        }
        Ok(None)
    }

    fn prefill(
        &self,
        config: &Config,
        state: &mut State,
        hidden: &Bound<'py, PyAny>,
    ) -> PyResult<Payload<'py>> {
        let py = self.request.py();
        let prompt = token_ids(&self.request.getattr("prompt_token_ids")?)?;
        let all = token_ids(&self.request.getattr("all_token_ids")?)?;
        let mut current = Prefill::new(self, hidden, true)?;
        if let Some(mut saved) = state.held.take() {
            saved.append(self.torch, &current)?;
            current.embed = saved.embed;
            current.hidden = saved.hidden;
        }
        // A new chunk zero starts a fresh sampled/captured decision. Flags
        // from a prior generation are never interpreted as saved rows.
        state.sampled = false;
        state.cut = self.sampled_tool()?;
        if !state.cut && !self.finished && rows(current.embed.bind(py))? == prompt.len() {
            if let Some(first) = self.sampled_row()? {
                current.embed = self.torch.cat(current.embed.bind(py), &first)?.unbind();
                state.sampled = true;
            }
        }
        if !state.cut && !self.finished && rows(current.embed.bind(py))? <= prompt.len() {
            state.held = Some(current);
            return Ok(None);
        }
        let meta = fields!(py, "finished" => self.torch.flag(self.finished)?);
        let packet = fields!(py, "meta" => &meta);
        if self.resumable {
            packet.set_item("embed", current.embeddings(current.embed.bind(py))?)?;
            packet.set_item("hidden_states", fields!(py, "output" => &current.hidden))?;
        } else {
            let merged = config.merge(
                self.torch,
                current.embed.bind(py),
                current.hidden.bind(py),
                &prompt,
            )?;
            packet.set_item("embed", current.embeddings(&merged)?)?;
            meta.set_item("prefill_holds_accept_hidden", true)?;
        }
        packet.set_item("ids", fields!(py, "all" => all, "prompt" => prompt))?;
        Voice::read(self.request)?.apply(&packet)?;
        Ok(Some(packet))
    }

    fn decode(&self, state: &mut State, projection_cache: bool) -> PyResult<Payload<'py>> {
        let py = self.request.py();
        if state.cut {
            return Ok(None);
        }
        if self.reached_tool()? {
            state.cut = true;
            // In capture mode this step still carries the last spoken row.
            if state.sampled {
                return Ok(None);
            }
        }
        let decode = if state.sampled {
            let Some(sampled) = self.sampled_row()? else {
                let raw = get(&self.embed, "sampled")?;
                if self.torch.is_tensor(&raw)? && numel(&raw)? == 0 {
                    return Ok(None);
                }
                if !self.finished && self.final_token()? != Some(true) {
                    return Err(PyRuntimeError::new_err(format!(
                        "Thinker sample embedding missing for request {}",
                        self.stream
                    )));
                }
                return Ok(None);
            };
            sampled
        } else {
            if rows(&self.capture)? > 1 {
                return Ok(None);
            }
            cpu(&self.capture)?
        };
        let embed = fields!(py, "decode" => &decode);
        if state.sampled && projection_cache {
            let ids = attr(self.request, "sampled_token_ids")?;
            if ids.is_instance_of::<PyList>()
                && ids.len()? == 1
                && ids
                    .get_item(0)?
                    .eq(attr(self.request, "last_output_token_id")?)?
            {
                let raw = decode
                    .call_method0("contiguous")?
                    .call_method1("view", (self.torch.0.getattr("uint8")?,))?
                    .call_method0("numpy")?;
                let digest = py
                    .import("hashlib")?
                    .call_method1("sha256", (raw,))?
                    .call_method0("hexdigest")?;
                let key = format!("{}:{digest}", decode.getattr("dtype")?);
                embed.set_item("decode_projection_keys", vec![key])?;
            }
        }
        let packet = fields!(py, "meta" => fields!(py, "finished" => self.torch.flag(self.finished)?), "embed" => embed);
        Voice::read(self.request)?.apply(&packet)?;
        Ok(Some(packet))
    }

    fn check_rows(&self, ids: &[i64]) -> PyResult<()> {
        let count = rows(&self.capture)?;
        if count != ids.len() {
            return Err(PyRuntimeError::new_err(format!(
                "Committed token/embedding mismatch for request {}: ids={} rows={count}",
                self.stream,
                ids.len()
            )));
        }
        Ok(())
    }

    fn span(
        &self,
        state: &mut State,
        mut ids: Vec<i64>,
        delta: Option<&[i64]>,
    ) -> PyResult<Payload<'py>> {
        self.check_rows(&ids)?;
        let py = self.request.py();
        let history = token_ids(&attr(self.request, "output_token_ids")?)?;
        let mut offset = 0;
        let start;
        if get(&self.meta, "consumed_input_span")?.is_truthy()? {
            let delta = delta.ok_or_else(|| {
                PyRuntimeError::new_err("Consumed input spans require the scheduler's token delta")
            })?;
            start = history.len().saturating_sub(delta.len() + 1);
            let limit = history
                .len()
                .saturating_sub(usize::from(self.finished && !self.resumable));
            let end = (start + ids.len()).min(limit).max(start);
            if !ids.starts_with(&history[start..end]) {
                return Err(PyRuntimeError::new_err(format!(
                    "Consumed token/embedding span does not match scheduler output for {}",
                    self.stream
                )));
            }
            ids.truncate(end - start);
        } else {
            // A split replay may include a seed already sent by the sampled
            // prefill. Drop both its id and its row before trimming to EOS.
            if state.sampled && get(&self.meta, "has_seed_row")?.is_truthy()? {
                ids.remove(0);
                offset = 1;
            }
            if let Some(d) = delta {
                ids.truncate(d.len() + usize::from(self.first));
            } else {
                let sampled = attr(self.request, "sampled_token_ids")?;
                if !sampled.is_none() {
                    ids.truncate(
                        committed_ids(self.torch, &sampled)?.len() + usize::from(self.first),
                    );
                }
            }
            let count = attr(self.request, "output_token_count")?;
            let count = if count.is_none() {
                history.len()
            } else {
                count.extract()?
            };
            start = count.saturating_sub(ids.len());
            if !self.resumable
                && (self.finished || attr(self.request, "output_stopped")?.is_truthy()?)
            {
                ids.pop();
            }
        }
        if let Some(end) = ids.iter().position(|&id| id == TOOL_CALL) {
            ids.truncate(end);
            state.cut = true;
        } else if ids.is_empty() {
            return Ok(None);
        }
        let end = start + ids.len();
        let spoken = cpu(&slice(&self.capture, offset, offset + ids.len() as isize)?)?;
        let meta = fields!(py,
            "finished" => self.torch.flag(self.finished)?,
            "decode_span" => true,
            "committed_token_count" => ids.len()
        );
        let packet = fields!(py, "meta" => meta);
        let saved = if self.first {
            // Chunk zero consumes all handoff state, including an earlier
            // sampled seed that was already considered for this span.
            state.sampled = false;
            state.held.take()
        } else {
            None
        };
        if let Some(prefill) = saved {
            let prompt = token_ids(&self.request.getattr("prompt_token_ids")?)?;
            let mut all = prompt.clone();
            all.extend(ids.first());
            let joined = self
                .torch
                .cat(prefill.embed.bind(py), &slice(&spoken, 0, 1)?)?;
            let embed = prefill.embeddings(&joined)?;
            embed.set_item("decode", slice(&spoken, 1, isize::MAX)?)?;
            embed.set_item("decode_token_start", start + 1)?;
            embed.set_item("decode_token_end", end)?;
            packet.set_item("embed", embed)?;
            packet.set_item("hidden_states", fields!(py, "output" => &prefill.hidden))?;
            packet.set_item("ids", fields!(py, "all" => all, "prompt" => prompt))?;
        } else if !ids.is_empty() {
            packet.set_item("embed", fields!(py, "decode" => spoken, "decode_token_start" => start, "decode_token_end" => end))?;
            packet.set_item("ids", fields!(py, "output" => ids))?;
        } else {
            return Ok(None);
        }
        Voice::read(self.request)?.apply(&packet)?;
        Ok(Some(packet))
    }

    fn streaming(&self, state: &mut State, hidden: &Bound<'py, PyAny>) -> PyResult<Payload<'py>> {
        let py = self.request.py();
        let ids = token_ids(&self.request.getattr("output_token_ids")?)?;
        let count = rows(&self.capture)?;
        if !ids.is_empty() {
            if count > 1 {
                state.cut = false;
                let all = token_ids(&self.request.getattr("all_token_ids")?)?;
                let prompt = token_ids(&self.request.getattr("prompt_token_ids")?)?;
                state.streaming = Some(Streaming {
                    saved: Prefill::new(self, hidden, false)?,
                    all: all[all.len().saturating_sub(count + 1)..].to_vec(),
                    prompt: prompt[prompt.len().saturating_sub(count)..].to_vec(),
                    voice: Voice::default(),
                });
                return Ok(None);
            }
            if state.cut {
                return Ok(None);
            }
            state.cut = self.reached_tool()?;
        } else if !self.finished {
            return Ok(None);
        }
        let packet =
            fields!(py, "meta" => fields!(py, "finished" => self.torch.flag(self.finished)?));
        let saved = if ids.is_empty() {
            None
        } else {
            state.streaming.take()
        };
        if let Some(mut segment) = saved {
            segment
                .saved
                .append(self.torch, &Prefill::new(self, hidden, false)?)?;
            packet.set_item("embed", fields!(py, "prefill" => segment.saved.embed))?;
            packet.set_item(
                "hidden_states",
                fields!(py, "output" => segment.saved.hidden),
            )?;
            packet.set_item(
                "ids",
                fields!(py, "all" => segment.all, "prompt" => segment.prompt),
            )?;
        } else {
            packet.set_item("embed", fields!(py, "decode" => cpu(&self.capture)?))?;
            packet.set_item("hidden_states", fields!(py, "output" => cpu(hidden)?))?;
            if !ids.is_empty() {
                packet.set_item("ids", fields!(py, "output" => ids))?;
            }
        }
        Voice::read(self.request)?.apply(&packet)?;
        Ok(Some(packet))
    }

    fn dflash_prefill(
        &self,
        state: &mut State,
        hidden: &Bound<'py, PyAny>,
    ) -> PyResult<Payload<'py>> {
        if let Some(segment) = state.streaming.as_mut() {
            segment
                .saved
                .append(self.torch, &Prefill::new(self, hidden, false)?)?;
        } else {
            state.cut = false;
            state.streaming = Some(Streaming {
                saved: Prefill::new(self, hidden, true)?,
                all: Vec::new(),
                prompt: Vec::new(),
                voice: Voice::read(self.request)?,
            });
        }
        if self.finished {
            // No decode follows a segment ending on the prefill sample.
            state.streaming = None;
        }
        Ok(None)
    }

    fn dflash_decode(
        &self,
        state: &mut State,
        mut ids: Vec<i64>,
        delta: &[i64],
    ) -> PyResult<Payload<'py>> {
        self.check_rows(&ids)?;
        let py = self.request.py();
        let saved = state.streaming.take();
        let kept =
            (delta.len() + usize::from(saved.is_some())).saturating_sub(usize::from(self.finished));
        ids.truncate(kept);
        if let Some(end) = ids.iter().position(|&id| id == TOOL_CALL) {
            ids.truncate(end);
            state.cut = true;
        }
        if ids.is_empty() {
            return Ok(None);
        }
        let spoken = cpu(&slice(&self.capture, 0, ids.len() as isize)?)?;
        let meta = fields!(py, "resumable" => true, "decode_span" => true, "committed_token_count" => ids.len());
        let packet = fields!(py, "meta" => &meta);
        if let Some(segment) = saved {
            let saved = segment.saved;
            let history = token_ids(&self.request.getattr("prompt_token_ids")?)?;
            let n = rows(saved.embed.bind(py))?;
            let prompt = &history[history.len().saturating_sub(n)..];
            let mut all = prompt.to_vec();
            all.push(ids[0]);
            let joined = self
                .torch
                .cat(saved.embed.bind(py), &slice(&spoken, 0, 1)?)?;
            let embed = saved.embeddings(&joined)?;
            embed.set_item("decode", slice(&spoken, 1, isize::MAX)?)?;
            packet.set_item("embed", embed)?;
            packet.set_item("hidden_states", fields!(py, "output" => saved.hidden))?;
            packet.set_item(
                "ids",
                fields!(py, "all" => all, "prompt" => prompt.to_vec()),
            )?;
            meta.set_item("replace_streaming_prompt", true)?;
            meta.set_item("num_processed_tokens", 0)?;
            meta.set_item("decode_flag", false)?;
            meta.set_item("next_stage_prompt_len", prompt::prompt_len(prompt, 1)?)?;
            segment.voice.apply(&packet)?;
        } else {
            packet.set_item("embed", fields!(py, "decode" => spoken))?;
            packet.set_item("ids", fields!(py, "output" => ids))?;
        }
        Ok(Some(packet))
    }
}
