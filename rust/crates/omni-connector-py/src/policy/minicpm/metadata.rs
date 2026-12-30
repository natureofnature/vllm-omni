// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use super::*;

pub(super) type Turn = (Option<i64>, Option<i64>);
pub(super) type Condition = (i64, i64, i64);

pub(super) fn scalar(value: &Bound<'_, PyAny>) -> PyResult<Option<i64>> {
    let py = value.py();
    let mut raw = value.clone();
    let mut seen = HashSet::new();
    while raw.is_instance_of::<PyList>() || raw.is_instance_of::<PyTuple>() {
        if raw.is_empty()? {
            return Ok(None);
        }
        if !seen.insert(raw.as_ptr()) {
            return Err(PyValueError::new_err("cyclic MiniCPM-o scalar"));
        }
        raw = raw.get_item(0)?;
    }
    if raw.is_none() {
        return Ok(None);
    }
    if raw.hasattr("detach")? {
        let flat = cpu(&raw)?.call_method1("reshape", (-1,))?;
        if numel(&flat)? == 0 {
            return Ok(None);
        }
        raw = flat.get_item(0)?.call_method0("item")?;
    }
    match py.import("builtins")?.call_method1("int", (raw,)) {
        Err(e) if e.is_instance_of::<PyTypeError>(py) || e.is_instance_of::<PyValueError>(py) => {
            Ok(None)
        }
        value => value?.extract().map(Some),
    }
}

pub(super) fn aborted(request: &Bound<'_, PyAny>) -> PyResult<bool> {
    if attr(request, "aborted")?.is(pyo3::types::PyBool::new(request.py(), true)) {
        return Ok(true);
    }
    let status = attr(&attr(request, "status")?, "name")?
        .extract::<Option<String>>()?
        .unwrap_or_default();
    Ok(["ABORT", "CANCEL", "IGNORED", "ERROR"]
        .iter()
        .any(|key| status.contains(key)))
}

pub(super) fn section<'py>(
    request: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(request.py());
    for key in ["additional_information", "model_intermediate_buffer"] {
        let info = attr(request, key)?;
        if delta::mapping(&info)? {
            let fields = get(&info, name)?;
            if delta::mapping(&fields)? {
                result.call_method1("update", (fields,))?;
            }
        }
    }
    Ok(result)
}

fn sampled_stop(request: &Bound<'_, PyAny>) -> PyResult<bool> {
    let ids = attr(&attr(request, "sampling_params")?, "stop_token_ids")?;
    let sampled = attr(request, "sampled_token_ids")?;
    if ids.is_truthy()? && !sampled.is_none() {
        for token in sampled.try_iter()? {
            if ids.contains(token?)? {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

pub(super) struct Segment<'py> {
    pub native: bool,
    pub turn: Turn,
    pub condition: Option<i64>,
    pub text: Option<Bound<'py, PyAny>>,
    pub turn_end: bool,
    pub speech_flush: bool,
    pub text_only: bool,
    pub live: bool,
    pub live_end: bool,
    pub terminal: bool,
    pub flush: bool,
}

impl<'py> Segment<'py> {
    pub fn read(torch: Torch<'_, 'py>, step: &Step<'_, 'py>) -> PyResult<Self> {
        let mut meta = step.output.py().None().into_bound(step.output.py());
        if delta::mapping(step.output)? {
            let candidate = get(step.output, "meta")?;
            if delta::mapping(&candidate)? {
                meta = candidate;
            }
        }
        let integer = |key| scalar(&get(&meta, key)?);
        let flag = |key| integer(key).map(|value| value.unwrap_or(0) != 0);
        let native = flag("native_duplex")?;
        let live = flag("minicpmo_live")?;
        let mut text = get(&meta, "llm_output_text_utf8")?;
        if (text.is_instance_of::<PyList>() || text.is_instance_of::<PyTuple>())
            && !text.is_empty()?
        {
            text = text.get_item(0)?;
        }
        let status = attr(step.request, "is_finished")?;
        let terminal = step.finished || (status.is_callable() && status.call0()?.is_truthy()?);
        Ok(Self {
            native,
            live,
            turn: (integer("duplex_epoch")?, integer("duplex_turn_id")?),
            condition: integer("streaming_condition_seq")?,
            text: torch.is_tensor(&text)?.then_some(text),
            turn_end: flag("turn_end")?,
            speech_flush: flag("speech_flush")?,
            text_only: flag("text_without_audio")?,
            live_end: live && flag("live_turn_end")?,
            terminal,
            flush: terminal || (native && sampled_stop(step.request)?),
        })
    }

    pub fn turn_key(&self) -> Option<(i64, i64)> {
        let (epoch, turn) = (self.turn.0?, self.turn.1?);
        (self.native && epoch >= 0 && turn >= 0).then_some((epoch, turn))
    }

    pub fn condition_key(&self) -> Option<Condition> {
        let (epoch, turn) = self.turn_key()?;
        let seq = self.condition?;
        (seq >= 0).then_some((epoch, turn, seq))
    }

    pub fn closes(&self) -> bool {
        self.flush
            && if self.live {
                self.live_end
            } else {
                !self.native || self.turn_end || self.speech_flush
            }
    }
}
