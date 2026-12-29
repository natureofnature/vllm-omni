// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! MusicGen-style de-delay: output[t][q] comes from raw[t + q][q].
//! V2 removes the two edge frames. V3 retains future context and cuts
//! the entire suffix at the first incomplete code vector.

use super::*;
use std::collections::VecDeque;

const WIDTH: usize = 8;
type Row = [i64; WIDTH];

#[derive(Default)]
struct History {
    raw: VecDeque<Row>,
    ready: VecDeque<Row>,
    aligned: usize,
    emitted: usize,
    invalid: bool,
}

fn diagonal(raw: &VecDeque<Row>, start: usize) -> Row {
    std::array::from_fn(|i| raw[start + i][i])
}

fn flat(rows: &VecDeque<Row>) -> Vec<i64> {
    (0..WIDTH)
        .flat_map(|q| rows.iter().map(move |row| row[q]))
        .collect()
}

fn tensor<'py>(torch: Torch<'_, 'py>, values: Vec<i64>) -> PyResult<Bound<'py, PyAny>> {
    if values.is_empty() {
        long_tensor(torch, "empty", 0)
    } else {
        torch.0.call_method1("tensor", (values,))
    }
}

impl History {
    fn push_v3(&mut self, row: Row) {
        self.raw.push_back(row);
        if self.raw.len() < WIDTH {
            return;
        }
        self.aligned += 1;
        let frame = diagonal(&self.raw, 0);
        self.raw.pop_front();
        self.invalid |= frame.iter().any(|v| !(0..1024).contains(v));
        if !self.invalid {
            self.ready.push_back(frame);
        }
    }

    fn push_v2(&mut self, row: Row) {
        if row.iter().any(|&x| x < 0) {
            return;
        }
        self.raw.push_back(row);
        if self.raw.len() == WIDTH + 2 {
            let frame = diagonal(&self.raw, 1).map(|v| v.min(1023));
            self.ready.push_back(frame);
            self.aligned += 1;
            self.raw.pop_front();
        }
    }

    fn finish_v2(&mut self) {
        if self.aligned != 0 || self.raw.is_empty() {
            return;
        }
        // The reference falls back to the undelayed rows for a stream
        // shorter than one diagonal. Preserve both frames for lengths 1,2.
        if self.raw.len() < WIDTH {
            if self.raw.len() >= 3 {
                self.raw.pop_front();
                self.raw.pop_back();
            }
            self.ready
                .extend(self.raw.drain(..).map(|row| row.map(|v| v.min(1023))));
        } else {
            for i in 0..=self.raw.len() - WIDTH {
                self.ready
                    .push_back(diagonal(&self.raw, i).map(|v| v.min(1023)));
            }
        }
        self.aligned = self.ready.len();
    }

    fn flush<'py>(
        &mut self,
        torch: Torch<'_, 'py>,
        cfg: &Schedule,
        finished: bool,
    ) -> PyResult<Payload<'py>> {
        if !cfg.v3 && finished {
            self.finish_v2();
        }
        let hold = if finished { 0 } else { cfg.hold };
        let pending = self
            .aligned
            .saturating_sub(hold)
            .saturating_sub(self.emitted);
        let target = if self.emitted == 0 {
            cfg.initial
        } else {
            cfg.steady
        };
        if pending < target && !finished {
            return Ok(None);
        }
        let left = cfg.left.min(self.emitted);
        let actual = pending.min(self.ready.len().saturating_sub(left));
        if actual == 0 {
            if !finished {
                return Ok(None);
            }
            return Ok(Some(packet(
                long_tensor(torch, "empty", 0)?,
                &meta(torch, true)?,
            )?));
        }
        let info = meta(torch, finished)?;
        info.set_item("left_context_size", left)?;
        if cfg.v3 {
            info.set_item("right_holdback_size", self.ready.len() - left - actual)?;
        }
        let data = packet(tensor(torch, flat(&self.ready))?, &info)?;
        self.emitted += actual;
        let drop = (left + actual).saturating_sub(cfg.left);
        self.ready.drain(..drop);
        Ok(Some(data))
    }
}

struct Schedule {
    v3: bool,
    steady: usize,
    initial: usize,
    left: usize,
    hold: usize,
}

struct Stream {
    cfg: Schedule,
    torch: Py<PyModule>,
    history: HashMap<String, History>,
}

fn streaming(config: Config<'_, '_>, v3: bool) -> PyResult<Box<dyn StagePolicy>> {
    let c = config.extra;
    let steady = schedule::width(c, "codec_chunk_frames", 25)?;
    let first = if v3 {
        setting(c, "initial_codec_chunk_frames", 0)?
    } else {
        0
    };
    let cfg = Schedule {
        steady,
        initial: if first == 0 {
            steady
        } else {
            first.min(steady)
        },
        left: setting(c, "codec_left_context_frames", 25)?,
        hold: if v3 {
            setting(c, "codec_right_holdback_frames", 4)?
        } else {
            0
        },
        v3,
    };
    Ok(Box::new(Stream {
        cfg,
        torch: c.py().import("torch")?.unbind(),
        history: HashMap::new(),
    }))
}

pub(in crate::policy) fn higgs_v2(
    _: &str,
    config: Config<'_, '_>,
) -> PyResult<Box<dyn StagePolicy>> {
    streaming(config, false)
}

pub(in crate::policy) fn higgs_v3(
    _: &str,
    config: Config<'_, '_>,
) -> PyResult<Box<dyn StagePolicy>> {
    streaming(config, true)
}

impl StagePolicy for Stream {
    fn row_width(&self) -> Option<usize> {
        self.cfg.v3.then_some(WIDTH)
    }
    fn allows_segments(&self) -> bool {
        false
    }

    fn build<'py>(&mut self, step: Step<'_, 'py>) -> PyResult<Payload<'py>> {
        let torch = Torch(self.torch.bind(step.output.py()));
        let id = step
            .request
            .getattr("external_req_id")?
            .extract::<String>()?;
        // V3's cursor already validated shape and selected exactly one row.
        // V2 intentionally consumes only the last row of a model step.
        let audio = if self.cfg.v3 {
            step.output.clone()
        } else {
            let frame = field(step.output, "codes", "audio")?;
            if torch.is_tensor(&frame)? && numel(&frame)? > 0 {
                match frame.getattr("ndim")?.extract::<usize>()? {
                    1 => frame,
                    2 => frame.get_item(-1)?,
                    _ => {
                        return Err(PyValueError::new_err(
                            "unexpected audio_codes shape for higgs_audio_v2",
                        ))
                    }
                }
            } else {
                step.output.py().None().into_bound(step.output.py())
            }
        };
        let finished = step.finished
            || (!self.cfg.v3
                && step.request.hasattr("is_finished")?
                && step.request.call_method0("is_finished")?.is_truthy()?);
        let state = self.history.entry(id.clone()).or_default();
        if !audio.is_none() {
            if numel(&audio)? != WIDTH {
                return Err(PyValueError::new_err("expected 8 codebooks per frame"));
            }
            let row = cpu(&audio)?
                .call_method0("long")?
                .call_method0("tolist")?
                .extract::<Row>()?;
            if self.cfg.v3 {
                state.push_v3(row);
            } else {
                state.push_v2(row);
            }
        } else if !finished {
            return Ok(None);
        }
        let packet = state.flush(torch, &self.cfg, finished)?;
        if finished {
            self.history.remove(&id);
        }
        Ok(packet)
    }
    fn clear(&mut self, stream: &str) {
        self.history.remove(stream);
    }
    fn emitted_frames(&self, stream: &str) -> Option<usize> {
        self.history.get(stream).map(|s| s.emitted)
    }
}

struct Full(Py<PyModule>);

fn whole(audio: &Bound<'_, PyAny>, prompt: bool) -> PyResult<Vec<i64>> {
    let shape = audio.getattr("shape")?.extract::<Vec<usize>>()?;
    if numel(audio)? % WIDTH != 0
        || (prompt && !(shape.len() == 1 || (shape.len() == 2 && shape[1] == WIDTH)))
    {
        return Err(PyValueError::new_err(
            "Higgs payload must contain complete codebook rows",
        ));
    }
    let mut state = History::default();
    let matrix = cpu(audio)?
        .call_method0("long")?
        .call_method1("reshape", (-1, WIDTH))?;
    let rows = matrix.call_method0("tolist")?.extract::<Vec<Row>>()?;
    if prompt && rows.len() < WIDTH {
        log(
            audio.py(),
            "warning",
            "Skipping invalid Higgs Audio v3 code sequence for Stage 1: insufficient frames",
        )?;
    }
    for row in rows {
        state.push_v3(row);
        if state.invalid {
            break;
        }
    }
    Ok(flat(&state.ready))
}

pub(in crate::policy) fn higgs_full(
    _: &str,
    config: Config<'_, '_>,
) -> PyResult<Box<dyn StagePolicy>> {
    Ok(Box::new(Full(config.extra.py().import("torch")?.unbind())))
}

impl StagePolicy for Full {
    fn build<'py>(&mut self, step: Step<'_, 'py>) -> PyResult<Payload<'py>> {
        let torch = Torch(self.0.bind(step.output.py()));
        let audio = field(step.output, "codes", "audio")?;
        let values = if torch.is_tensor(&audio)? && numel(&audio)? > 0 {
            whole(&audio, false)?
        } else {
            Vec::new()
        };
        Ok(Some(packet(tensor(torch, values)?, &meta(torch, true)?)?))
    }
}

struct Prompt;

pub(in crate::policy) fn higgs_input() -> Box<dyn InputTransform> {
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
        let torch = py.import("torch")?;
        let result = PyList::empty(py);
        for source in sources.try_iter()? {
            let source = source?;
            if !source.getattr("finished")?.is_truthy()? {
                continue;
            }
            let output = source.getattr("outputs")?.get_item(0)?;
            let audio = get(
                &get(&attr(&output, "multimodal_output")?, "codes")?,
                "audio",
            )?;
            if Torch(&torch).is_tensor(&audio)? {
                let item = placeholder(py, 0)?;
                if numel(&audio)? > 0 {
                    item.set_item("prompt_token_ids", whole(&audio, true)?)?;
                }
                result.append(item)?;
            } else {
                let item = PyDict::new(py);
                item.set_item("prompt_token_ids", [0])?;
                result.append(item)?;
            }
        }
        Ok(result)
    }
}

/// Higgs v2 full carries all codes in the scheduler prompt. There is no
/// connector packet, placeholder or worker receive for this route.
struct EnginePrompt;

pub(in crate::policy) fn higgs_v2_input() -> Box<dyn InputTransform> {
    Box::new(EnginePrompt)
}

fn v2_prompt(audio: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
    let shape = audio.getattr("shape")?.extract::<Vec<usize>>()?;
    let (time, width) = match shape.as_slice() {
        [n] if n % WIDTH == 0 => (n / WIDTH, WIDTH),
        [n, q] => (*n, *q),
        _ => {
            return Err(PyValueError::new_err(
                "Higgs v2 requires audio rows or complete flat 8-codebook frames",
            ))
        }
    };
    let matrix = cpu(audio)?
        .call_method0("long")?
        .call_method1("reshape", (time, width))?;
    let values = matrix.call_method0("tolist")?.extract::<Vec<Vec<i64>>>()?;
    let delayed = time >= width;
    let frames = if delayed { time - width + 1 } else { time };
    let trim = usize::from(frames >= 3);
    let mut ids = Vec::with_capacity(width * (frames - 2 * trim));
    for q in 0..width {
        let start = if delayed { q } else { 0 };
        for row in &values[start + trim..start + frames - trim] {
            ids.push(row[q].clamp(0, 1023));
        }
    }
    Ok(ids)
}

impl InputTransform for EnginePrompt {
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
            let source = item?;
            if !source.getattr("finished")?.is_truthy()? {
                continue;
            }
            let data = source
                .getattr("outputs")?
                .get_item(0)?
                .getattr("multimodal_output")?;
            let audio = data
                .call_method1("get", ("codes", PyDict::new(py)))?
                .call_method1("get", ("audio",))?;
            let prompt = placeholder(py, 0)?;
            if torch.is_tensor(&audio)? && numel(&audio)? > 0 {
                prompt.set_item("prompt_token_ids", v2_prompt(&audio)?)?;
            }
            result.append(prompt)?;
        }
        Ok(result)
    }
}
