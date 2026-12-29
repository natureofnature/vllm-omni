// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Talker -> Code2Wav. Keep one bounded, ordered window per stream. A
//! deferred compact row and a row processed by build() share the same cursor.

use super::*;
use std::collections::VecDeque;

const CODEBOOK_SIZE: i64 = 2048;

struct Schedule {
    initial: usize,
    steady: usize,
    left: usize,
    ramp: Vec<usize>,
    state_slots: bool,
    compact: bool,
}

fn integer(value: &Bound<'_, PyAny>) -> PyResult<usize> {
    if let Ok(v) = value.extract::<usize>() {
        return Ok(v);
    }
    value
        .py()
        .import("builtins")?
        .getattr("int")?
        .call1((value,))?
        .extract()
}

fn setting(extra: &Bound<'_, PyDict>, key: &str, default: usize) -> PyResult<usize> {
    let Some(v) = extra.get_item(key)? else {
        return Ok(default);
    };
    if default == 0 && !v.is_truthy()? {
        return Ok(0);
    }
    integer(&v).map_err(|_| PyValueError::new_err(format!("invalid nonnegative {key}")))
}

fn parse_ramp(value: &Bound<'_, PyAny>) -> Option<Vec<usize>> {
    // Match parse_chunk_ramp: malformed optional schedules use the fixed
    // schedule. Its last width need not equal the steady width.
    let ramp = if let Ok(text) = value.extract::<String>() {
        text.split(',')
            .map(|s| s.trim().parse().ok())
            .collect::<Option<Vec<_>>>()?
    } else {
        value
            .try_iter()
            .ok()?
            .map(|item| integer(&item.ok()?).ok())
            .collect::<Option<Vec<_>>>()?
    };
    (ramp.len() >= 2 && !ramp.contains(&0)).then_some(ramp)
}

impl Schedule {
    fn read(extra: &Bound<'_, PyDict>) -> PyResult<Self> {
        let steady = setting(extra, "codec_chunk_frames", 25)?;
        if steady == 0 {
            return Err(PyValueError::new_err("codec_chunk_frames must be positive"));
        }
        let raw = get(extra, "codec_chunk_ramp")?;
        let ramp = parse_ramp(&raw).unwrap_or_default();
        let warning = match ramp.last() {
            None if !raw.is_none() => {
                Some("invalid codec_chunk_ramp; using the fixed schedule".to_owned())
            }
            Some(&last) if last != steady => Some(format!(
                "codec_chunk_ramp ends at {last}, different from codec_chunk_frames={steady}"
            )),
            _ => None,
        };
        if let Some(warning) = warning {
            extra
                .py()
                .import("logging")?
                .call_method1("getLogger", ("vllm_omni.rust_full.qwen3",))?
                .call_method1("warning", (warning,))?;
        }
        let initial = if ramp.is_empty() {
            setting(extra, "initial_codec_chunk_frames", 0)?
        } else {
            0
        };
        Ok(Self {
            initial,
            steady,
            left: setting(extra, "codec_left_context_frames", 25)?,
            ramp,
            state_slots: get(extra, "codec_state_slots")?.is_truthy()?,
            compact: !raw.is_truthy()? && get(extra, "talker_compact_frames")?.is_truthy()?,
        })
    }

    fn width(&self, index: usize) -> usize {
        if index == 0 && self.initial != 0 {
            self.initial
        } else {
            self.ramp.get(index).copied().unwrap_or(self.steady)
        }
    }
}

#[derive(Default)]
struct Window {
    frames: VecDeque<Py<PyAny>>,
    pending: usize,
    segment_index: usize,
}

impl Window {
    fn append(&mut self, frame: Bound<'_, PyAny>) {
        self.frames.push_back(frame.unbind());
        self.pending += 1;
    }

    fn advance(&mut self, schedule: &Schedule) {
        // The fixed-size warmup is special: it is replayed in its entirety
        // on the second packet only. Future context excludes these rows.
        let retain = match (schedule.initial, self.segment_index) {
            (0, _) => schedule.left,
            (initial, 0) => initial,
            (_, 1) => schedule.left.min(self.pending),
            _ => schedule.left,
        };
        self.frames
            .drain(..self.frames.len().saturating_sub(retain));
        self.pending = 0;
        self.segment_index += 1;
    }
}

pub(super) struct Codec {
    schedule: Schedule,
    windows: HashMap<String, Window>,
}

impl Codec {
    pub(super) fn new(extra: &Bound<'_, PyDict>) -> PyResult<Self> {
        Ok(Self {
            schedule: Schedule::read(extra)?,
            windows: HashMap::new(),
        })
    }

    pub(super) fn clear(&mut self, stream: &str) {
        self.windows.remove(stream);
    }

    pub(super) fn defer(&mut self, stream: &str, payload: &Bound<'_, PyDict>) -> PyResult<bool> {
        if !self.schedule.compact
            || !is_true(&get(payload, "meta.owned_frame")?)
            || get(payload, "meta.first_audio")?.is_truthy()?
        {
            return Ok(false);
        }
        let window = self.windows.entry(stream.to_owned()).or_default();
        if window.pending + 1 >= self.schedule.width(window.segment_index) {
            return Ok(false);
        }
        let row = payload
            .get_item("codes.audio")?
            .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err("codes.audio"))?;
        window.append(row);
        Ok(true)
    }

    pub(super) fn build<'py>(
        &mut self,
        torch: Torch<'_, 'py>,
        output: &Bound<'py, PyAny>,
        request: &Bound<'py, PyAny>,
        finished: bool,
        index: usize,
    ) -> PyResult<Payload<'py>> {
        let py = output.py();
        let stream = request.getattr("external_req_id")?.extract::<String>()?;
        let meta = get(output, "meta")?;
        let frame = codec_frame(
            torch,
            &get(&get(output, "codes")?, "audio")?,
            &meta,
            request,
        )?;
        if frame.is_none() && !finished {
            return Ok(None);
        }
        let window = self.windows.entry(stream).or_default();
        if let Some(row) = frame {
            window.append(row);
        }
        if window.pending == 0
            || (!finished && window.pending < self.schedule.width(window.segment_index))
        {
            return Ok(None);
        }

        let frames = PyList::new(py, window.frames.iter().map(|f| f.bind(py)))?;
        let audio = torch
            .0
            .call_method1("cat", (frames,))?
            .call_method1("transpose", (0, 1))?
            .call_method1("reshape", (-1,))?;
        let flag = get(&meta, "first_audio")?;
        let first = if torch.is_tensor(&flag)? {
            numel(&flag)? != 0 && last_flag(&flag)?
        } else {
            flag.is_truthy()?
        };
        let metadata = fields!(py,
            "first_audio" => torch.flag(first && index == 0)?,
            "left_context_size" => window.frames.len() - window.pending,
            "finished" => torch.flag(finished)?
        );
        if self.schedule.state_slots {
            metadata.set_item("chunk_seq", index)?;
            if self.schedule.ramp.is_empty() {
                metadata.set_item("is_segment_start", window.segment_index == 0)?;
            }
        }
        let packet = fields!(py, "codes" => fields!(py, "audio" => audio), "meta" => metadata);
        window.advance(&self.schedule);
        Ok(Some(packet))
    }
}

fn last_flag(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    value
        .call_method1("reshape", (-1,))?
        .get_item(-1)?
        .call_method0("item")?
        .is_truthy()
}

fn codec_frame<'py>(
    torch: Torch<'_, 'py>,
    codes: &Bound<'py, PyAny>,
    meta: &Bound<'py, PyAny>,
    request: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    if !torch.is_tensor(codes)? {
        return Ok(None);
    }
    if is_true(&get(meta, "owned_frame")?) {
        return Ok(Some(codes.clone()));
    }
    let valid = get(meta, "codec_frame_valid")?;
    if torch.is_tensor(&valid)? && numel(&valid)? > 0 {
        if codes.getattr("ndim")?.extract::<usize>()? != 2
            || rows(codes)? == 0
            || !last_flag(&valid)?
        {
            return Ok(None);
        }
        // The upstream batch can be reused as soon as this step retires.
        let row = slice(codes, -1, isize::MAX)?
            .call_method0("long")?
            .call_method0("clone")?;
        return Ok(Some(row));
    }
    if numel(codes)? == 0 || !codes.call_method0("any")?.is_truthy()? {
        return Ok(None);
    }
    let params = attr(request, "sampling_params")?;
    let stop_ids = attr(&params, "stop_token_ids")?;
    let stop_id = attr(&params, "stop_token_id")?;
    let first = codes.get_item((0, 0))?.call_method0("item")?;
    if (!stop_ids.is_none() && stop_ids.contains(&first)?) || first.eq(&stop_id)? {
        return Ok(None);
    }
    Ok(Some(codes.clone()))
}

pub(super) fn full<'py>(
    torch: Torch<'_, 'py>,
    output: &Bound<'py, PyAny>,
    request: &Bound<'py, PyAny>,
) -> PyResult<Payload<'py>> {
    let py = output.py();
    let mut codes = get(output, "codes.audio")?;
    if codes.is_none() {
        codes = get(&get(output, "codes")?, "audio")?;
    }
    if codes.is_none() {
        return Ok(None);
    }
    if !torch.is_tensor(&codes)? {
        codes = torch.0.call_method1("as_tensor", (codes,))?;
    }
    if numel(&codes)? == 0 {
        return Ok(None);
    }
    codes = codes.call_method0("long")?;
    if codes.getattr("ndim")?.extract::<usize>()? == 2 {
        // Prompt padding precedes the generated rows. Align both tails and
        // reject control ids as well as invalid codebooks in any channel.
        let ids = token_ids(&attr(request, "output_token_ids")?)?;
        let count = rows(&codes)?.min(ids.len());
        if count == 0 {
            return Ok(None);
        }
        let aligned = slice(&codes, -(count as isize), isize::MAX)?;
        let valid = ids[ids.len() - count..]
            .iter()
            .map(|id| (0..CODEBOOK_SIZE).contains(id))
            .collect();
        let id_mask = torch.mask(valid, &aligned)?;
        let high = aligned
            .call_method1("amax", (1,))?
            .call_method1("lt", (CODEBOOK_SIZE,))?;
        let low = aligned
            .call_method1("amin", (1,))?
            .call_method1("ge", (0,))?;
        let mask = id_mask
            .call_method1("logical_and", (high,))?
            .call_method1("logical_and", (low,))?;
        codes = aligned.get_item(mask)?;
        if numel(&codes)? == 0 {
            return Ok(None);
        }
    }
    let audio = codes
        .call_method1("transpose", (0, 1))?
        .call_method0("cpu")?
        .call_method1("reshape", (-1,))?
        .call_method0("tolist")?;
    Ok(Some(fields!(py,
        "codes" => fields!(py, "audio" => audio),
        "meta" => fields!(py, "finished" => torch.flag(true)?)
    )))
}
