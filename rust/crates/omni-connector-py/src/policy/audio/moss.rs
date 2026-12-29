// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! MOSS Local and Realtime send raw codec deltas. The delay model sends
//! cumulative grids whose diagonals can be decoded only at the final flush.

use super::*;
use pyo3::buffer::PyBuffer;
use pyo3::types::PyTuple;
use std::collections::{hash_map::Entry, VecDeque};

const PAD: i64 = 1024;

#[derive(Default)]
struct Grid {
    width: usize,
    cells: Vec<i64>,
}

impl Grid {
    fn rows(&self) -> usize {
        self.cells.len().checked_div(self.width).unwrap_or(0)
    }

    fn read(
        value: &Bound<'_, PyAny>,
        shape: &[usize],
        start: usize,
        tensor: bool,
    ) -> PyResult<Self> {
        let (n, width) = match shape {
            [width] => (1, *width),
            [n, width] => (*n, *width),
            _ => return Err(PyValueError::new_err("MOSS raw codec frames must be 2-D")),
        };
        if start >= n || width == 0 {
            return Ok(Self::default());
        }
        let tail = if start == 0 {
            value.clone()
        } else {
            slice(value, start as isize, n as isize)?
        };
        let array = if tensor {
            cpu(&tail)?.call_method0("numpy")?
        } else {
            tail
        };
        // CPU tensors and the partitioned Local NumPy views take the same
        // ownership path. PyBuffer also handles strided and reversed rows.
        let py = value.py();
        let cells = if let Ok(buf) = PyBuffer::<i64>::get(&array) {
            buf.to_vec(py)?
        } else if let Ok(buf) = PyBuffer::<i32>::get(&array) {
            buf.to_vec(py)?.into_iter().map(i64::from).collect()
        } else {
            PyBuffer::<i64>::get(&array.call_method1("astype", ("int64",))?)?.to_vec(py)?
        };
        if (n - start).checked_mul(width) != Some(cells.len()) {
            return Err(PyValueError::new_err("MOSS inconsistent codec grid shape"));
        }
        Ok(Self { width, cells })
    }

    fn flatten(&self, delay: bool) -> Vec<i64> {
        let n = self.rows();
        let width = self.width;
        if n == 0 || delay && n <= width {
            return Vec::new();
        }
        // The reference deliberately emits silence for exactly NQ input
        // rows. All-pad filtering happens *after* the per-codebook delay.
        let samples = if delay { n - width + 1 } else { n };
        let cell = |t: usize, q: usize| {
            let row = if delay { t + q } else { t };
            self.cells[row * width + q]
        };
        let keep: Vec<_> = (0..samples)
            .filter(|&t| (0..width).any(|q| cell(t, q) != PAD))
            .collect();
        let mut ids = Vec::with_capacity(keep.len() * width);
        for q in 0..width {
            ids.extend(keep.iter().map(|&t| cell(t, q)));
        }
        ids
    }
}

fn reference(torch: Torch<'_, '_>, info: &Bound<'_, PyAny>) -> PyResult<Grid> {
    // EngineCore payload entries are flattened. Plain prompt dictionaries
    // remain nested, even when they also contain a dotted metadata key.
    let direct = info.is_instance_of::<PyDict>();
    let mut count = if direct {
        let meta = get(info, "meta")?;
        if meta.is_truthy()? {
            meta.call_method1("get", ("ref_code_len", 0))?
        } else {
            return Ok(Grid::default());
        }
    } else {
        let value = additional(info, "meta.ref_code_len")?;
        if value.is_none() {
            return Ok(Grid::default());
        }
        value
    };
    if count.is_instance_of::<PyList>() || count.is_instance_of::<PyTuple>() {
        if count.is_empty()? {
            return Ok(Grid::default());
        }
        count = count.get_item(0)?;
    }
    if count.is_none() {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "null MOSS ref_code_len",
        ));
    }
    let invalid = || {
        PyValueError::new_err(
            "MOSS continuation requires ref_code_len frames in the prompt's codes.ref grid",
        )
    };
    let length = integer(&count).map_err(|_| invalid())?;
    if length == 0 {
        return Ok(Grid::default());
    }
    let codes = if direct {
        get(&get(info, "codes")?, "ref")?
    } else {
        additional(info, "codes.ref")?
    };
    if !torch.is_tensor(&codes)? {
        return Err(invalid());
    }
    let shape = codes.getattr("shape")?.extract::<Vec<usize>>()?;
    if shape.len() != 2 || length > shape[0] || shape[1] == 0 {
        return Err(invalid());
    }
    Grid::read(&codes, &shape, shape[0] - length, true)
}

fn stream_id(request: &Bound<'_, PyAny>) -> PyResult<String> {
    let mut id = attr(request, "external_req_id")?;
    if id.is_none() {
        id = attr(request, "request_id")?;
    }
    if id.is_none() {
        return Err(PyValueError::new_err("missing MOSS request ID"));
    }
    id.str()?.extract()
}

struct Delay {
    torch: Py<PyModule>,
    streams: HashMap<String, Grid>,
}

pub(in crate::policy) fn moss_delay(
    _: &str,
    config: Config<'_, '_>,
) -> PyResult<Box<dyn StagePolicy>> {
    Ok(Box::new(Delay {
        torch: config.extra.py().import("torch")?.unbind(),
        streams: HashMap::new(),
    }))
}

impl StagePolicy for Delay {
    fn clear(&mut self, stream: &str) {
        self.streams.remove(stream);
    }

    fn build<'py>(&mut self, step: Step<'_, 'py>) -> PyResult<Payload<'py>> {
        let py = step.request.py();
        let torch = Torch(self.torch.bind(py));
        let stream = stream_id(step.request)?;
        let audio = field(step.output, "codes", "audio")?;
        if torch.is_tensor(&audio)? && numel(&audio)? != 0 {
            let shape = audio.getattr("shape")?.extract::<Vec<usize>>()?;
            if shape.len() != 2 {
                return Err(PyValueError::new_err(
                    "MOSS delay grid needs [time, codebook]",
                ));
            }
            let grid = self.streams.entry(stream.clone()).or_default();
            if shape[0] > grid.rows() {
                if grid.width != 0 && grid.width != shape[1] {
                    return Err(PyValueError::new_err("MOSS delay grid width changed"));
                }
                let tail = Grid::read(&audio, &shape, grid.rows(), true)?;
                grid.width = tail.width;
                grid.cells.extend(tail.cells);
            }
        }
        if !step.finished {
            return Ok(None);
        }
        let Some(grid) = self.streams.remove(&stream) else {
            return Ok(None);
        };
        let metadata = meta(torch, true)?;
        metadata.set_item("left_context_size", 0)?;
        Ok(Some(packet(
            PyList::new(py, grid.flatten(true))?.into_any(),
            &metadata,
        )?))
    }
}

struct Schedule {
    steady: usize,
    initial: usize,
    ramp: Vec<usize>,
}

impl Schedule {
    fn read(extra: &Bound<'_, PyDict>) -> PyResult<Self> {
        let steady = match extra.get_item("codec_chunk_frames")? {
            Some(v) if v.is_truthy()? => schedule::width(extra, "codec_chunk_frames", 15)?,
            _ => 15,
        };
        let initial = setting(extra, "initial_codec_chunk_frames", 0)?;
        if initial > steady {
            log(
                extra.py(),
                "warning",
                &format!(
                    "initial_codec_chunk_frames={initial} > codec_chunk_frames={steady}, clamping."
                ),
            )?;
        }
        let raw = get(extra, "codec_chunk_ramp")?;
        let ramp = parse_ramp(&raw).unwrap_or_default();
        if !raw.is_none() && ramp.is_empty() {
            log(
                extra.py(),
                "warning",
                "invalid codec_chunk_ramp, using the fixed schedule",
            )?;
        } else if ramp.last().is_some_and(|&last| last != steady) {
            log(
                extra.py(),
                "warning",
                "codec_chunk_ramp ends at a width different from codec_chunk_frames",
            )?;
        }
        Ok(Self {
            steady,
            initial: initial.min(steady),
            ramp,
        })
    }

    fn width(&self, state: &Pending, index: usize) -> usize {
        if !self.ramp.is_empty() {
            self.ramp.get(state.emitted).copied().unwrap_or(self.steady)
        } else if self.initial > 0 && index == 0 && !state.first {
            self.initial
        } else {
            self.steady
        }
    }
}

#[derive(Default)]
struct Pending {
    width: usize,
    cells: VecDeque<i64>,
    prefix: Grid,
    first: bool,
    emitted: usize,
}

impl Pending {
    fn append(
        &mut self,
        next: Grid,
        torch: Torch<'_, '_>,
        step: &mut Step<'_, '_>,
    ) -> PyResult<()> {
        if next.width > 0
            && ((self.width > 0 && next.width != self.width)
                || (self.prefix.width > 0 && self.prefix.width != next.width))
        {
            return Err(PyValueError::new_err("MOSS raw codec grid width changed"));
        }
        if !self.first {
            let flag = field(step.output, "meta", "first_audio")?;
            self.first = if torch.is_tensor(&flag)? {
                numel(&flag)? > 0
                    && flag
                        .call_method1("reshape", (-1,))?
                        .get_item(-1)?
                        .is_truthy()?
            } else {
                flag.is_truthy()?
            };
        }
        if next.width > 0 {
            self.width = next.width;
            for row in next.cells.chunks_exact(next.width) {
                if row.iter().all(|&v| v == PAD) {
                    step.counts.placeholder_frames += 1;
                } else {
                    self.cells.extend(row);
                }
            }
        }
        Ok(())
    }

    fn emit<'py>(
        &mut self,
        torch: Torch<'_, 'py>,
        stream: &str,
        threshold: usize,
        last: bool,
    ) -> PyResult<Payload<'py>> {
        let pending = self.cells.len().checked_div(self.width).unwrap_or(0);
        if !last && pending < threshold {
            return Ok(None);
        }
        // A terminal call flushes the whole suffix. Without a suffix it
        // must explicitly replace the previous codes or warm-up prompt.
        let n = if last { pending } else { threshold };
        let left = if n == 0 { 0 } else { self.prefix.rows() };
        let total = left + n;
        let mut ids = Vec::with_capacity(total * self.width);
        if n != 0 {
            for q in 0..self.width {
                ids.extend((0..left).map(|i| self.prefix.cells[i * self.width + q]));
                ids.extend((0..n).map(|i| self.cells[i * self.width + q]));
            }
        }
        let audio = long_tensor(torch, "empty", ids.len())?;
        if !ids.is_empty() {
            PyBuffer::<i64>::get(&audio.call_method0("numpy")?)?
                .copy_from_slice(audio.py(), &ids)?;
        }
        let data = meta(torch, last)?;
        data.set_item("req_id", [stream])?;
        data.set_item("left_context_size", left)?;
        data.set_item("codec_chunk_frames", total)?;
        data.set_item("codec_left_context_frames", left)?;
        if self.first {
            data.set_item("first_audio", torch.flag(true)?)?;
        }
        if n > 0 {
            data.set_item("code_flat_numel", ids.len())?;
        }
        data.set_item("stream_finished", torch.flag(last)?)?;
        let payload = packet(audio, &data)?;
        payload.set_item("request_id", stream)?;
        self.cells.drain(..n * self.width);
        self.prefix = Grid::default();
        self.emitted += 1;
        Ok(Some(payload))
    }
}

struct Raw {
    torch: Py<PyModule>,
    array: Py<PyAny>,
    schedule: Schedule,
    streams: HashMap<String, Pending>,
}

pub(in crate::policy) fn moss_raw(
    _: &str,
    config: Config<'_, '_>,
) -> PyResult<Box<dyn StagePolicy>> {
    let py = config.extra.py();
    Ok(Box::new(Raw {
        torch: py.import("torch")?.unbind(),
        array: py.import("numpy")?.getattr("ndarray")?.unbind(),
        schedule: Schedule::read(config.extra)?,
        streams: HashMap::new(),
    }))
}

impl StagePolicy for Raw {
    fn clear(&mut self, stream: &str) {
        self.streams.remove(stream);
    }

    fn reset_segment(&mut self, stream: &str) {
        // A committed segment is flushed by build(finished=true) first.
        // A ramp reset by itself must not discard unsent frames or reattach
        // the continuation prefix that was already delivered.
        if let Some(state) = self.streams.get_mut(stream) {
            state.emitted = 0;
        }
    }

    fn build<'py>(&mut self, mut step: Step<'_, 'py>) -> PyResult<Payload<'py>> {
        let py = step.request.py();
        let torch = Torch(self.torch.bind(py));
        let stream = stream_id(step.request)?;
        let audio = field(step.output, "codes", "audio")?;
        let tensor = torch.is_tensor(&audio)?;
        let next = if (tensor && numel(&audio)? != 0)
            || (audio.is_instance(self.array.bind(py))? && audio.getattr("size")?.is_truthy()?)
        {
            Grid::read(
                &audio,
                &audio.getattr("shape")?.extract::<Vec<usize>>()?,
                0,
                tensor,
            )?
        } else {
            Grid::default()
        };
        let state = match self.streams.entry(stream.clone()) {
            Entry::Occupied(entry) => {
                let state = entry.into_mut();
                state.append(next, torch, &mut step)?;
                state
            }
            Entry::Vacant(entry) => {
                let mut state = Pending {
                    prefix: reference(torch, &attr(step.request, "additional_information")?)?,
                    ..Pending::default()
                };
                state.append(next, torch, &mut step)?;
                entry.insert(state)
            }
        };
        let threshold = self.schedule.width(state, step.chunk_index);
        let result = state.emit(torch, &stream, threshold, step.finished)?;
        if step.finished {
            self.streams.remove(&stream);
        }
        Ok(result)
    }
}

struct Prompt;

pub(in crate::policy) fn moss_input() -> Box<dyn InputTransform> {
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
        let prefix = match prompt {
            Some(p) if p.is_instance_of::<PyDict>() => {
                reference(torch, &get(p, "additional_information")?)?
            }
            _ => Grid::default(),
        };
        let result = PyList::empty(py);
        for (i, source) in sources.try_iter()?.enumerate() {
            let outputs = source?.getattr("outputs")?;
            let grid = if outputs.is_truthy()? {
                let data = attr(&outputs.get_item(0)?, "multimodal_output")?;
                let audio = get(&get(&data, "codes")?, "audio")?;
                if torch.is_tensor(&audio)? && numel(&audio)? != 0 {
                    Grid::read(
                        &audio,
                        &audio.getattr("shape")?.extract::<Vec<usize>>()?,
                        0,
                        true,
                    )?
                } else {
                    Grid::default()
                }
            } else {
                Grid::default()
            };
            let mut ids = grid.flatten(false);
            let item = PyDict::new(py);
            if ids.is_empty() {
                item.set_item("prompt_token_ids", PyList::empty(py))?;
                log(
                    py,
                    "warning",
                    &format!("talker2codec: no audio codes in stage output {i}; emitting silence."),
                )?;
            } else {
                if prefix.width > 0 {
                    if prefix.width != grid.width {
                        return Err(PyValueError::new_err(
                            "MOSS reference width differs from audio",
                        ));
                    }
                    let mut joined = Vec::with_capacity(prefix.cells.len() + ids.len());
                    let frames = ids.len() / grid.width;
                    for (q, column) in ids.chunks_exact(frames).enumerate() {
                        joined
                            .extend((0..prefix.rows()).map(|t| prefix.cells[t * prefix.width + q]));
                        joined.extend(column);
                    }
                    ids = joined;
                }
                item.set_item("prompt_token_ids", ids)?;
                let data = PyDict::new(py);
                data.set_item("left_context_size", prefix.rows())?;
                let extra = PyDict::new(py);
                extra.set_item("meta", data)?;
                item.set_item("additional_information", extra)?;
            }
            result.append(item)?;
        }
        Ok(result)
    }
}
