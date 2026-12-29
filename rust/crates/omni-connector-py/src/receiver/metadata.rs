// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Built-in scheduling metadata for streaming and full stage inputs.
//! Custom full-payload adapters require explicit rejection at plane selection.

use super::payload::{audio, section, Schema};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyInt, PyList, PyTuple};

pub(super) struct Boundary {
    pub(super) finished: bool,
    pub(super) segment: bool,
    replace: bool,
    pub(super) skip: bool,
}

impl Boundary {
    pub(super) fn read(
        schema: &Schema,
        data: &Bound<'_, PyDict>,
        resumable: bool,
    ) -> PyResult<Self> {
        let meta = section(data, "meta")?.unwrap_or_else(|| PyDict::new(data.py()));
        let flag = |name: &str| -> PyResult<bool> {
            match meta.get_item(name)? {
                Some(value) => value.is_truthy(),
                None => Ok(false),
            }
        };
        let finished = match meta.get_item("finished")? {
            Some(v) if schema.is_tensor(&v)? => {
                v.call_method0("numel")?.extract::<usize>()? == 1
                    && v.call_method0("item")?.is_truthy()?
            }
            Some(v) => v.is_truthy()?,
            None => false,
        };
        Ok(Self {
            finished,
            segment: resumable && flag("is_segment_finished")?,
            replace: resumable && flag("replace_streaming_prompt")?,
            skip: finished
                && meta
                    .get_item("skip_generation")?
                    .is_some_and(|v| v.is(PyBool::new(data.py(), true))),
        })
    }
}

fn integer(value: &Bound<'_, PyAny>) -> PyResult<i64> {
    if value.is_instance_of::<PyInt>() {
        value.extract()
    } else {
        value.py().get_type::<PyInt>().call1((value,))?.extract()
    }
}

// Match the wire bounds even for direct inputs. A compact array with a
// zero trailing dimension can expand to millions of empty lists in tolist().
const MAX_PROMPT_DEPTH: usize = 64;
const MAX_PROMPT_NODES: usize = 1 << 20;

fn flatten(
    value: &Bound<'_, PyAny>,
    out: &mut Vec<i64>,
    depth: usize,
    remaining: &mut usize,
) -> PyResult<()> {
    let too_large = || PyValueError::new_err("prompt IDs exceed nesting or item limit");
    if depth > MAX_PROMPT_DEPTH || *remaining == 0 {
        return Err(too_large());
    }
    *remaining -= 1;
    if value.is_instance_of::<PyInt>() {
        out.push(value.extract()?);
        return Ok(());
    }
    let sequence =
        |v: &Bound<'_, PyAny>| v.is_instance_of::<PyList>() || v.is_instance_of::<PyTuple>();
    let converted;
    let node = if !sequence(value) && value.hasattr("tolist")? {
        if value.hasattr("shape")? {
            let shape = value.getattr("shape")?.extract::<Vec<usize>>()?;
            if shape.len() > MAX_PROMPT_DEPTH - depth {
                return Err(too_large());
            }
            let mut budget = *remaining;
            let mut count = 1usize;
            for dimension in shape {
                count = count.checked_mul(dimension).ok_or_else(too_large)?;
                budget = budget.checked_sub(count).ok_or_else(too_large)?;
            }
        }
        // NumPy longdouble.tolist() may itself return a longdouble. Convert
        // at most once per node and apply int to any resulting scalar.
        converted = value.call_method0("tolist")?;
        &converted
    } else {
        value
    };
    if sequence(node) {
        if node.len()? > *remaining {
            return Err(too_large());
        }
        for item in node.try_iter()? {
            flatten(&item?, out, depth + 1, remaining)?;
        }
    } else {
        out.push(integer(node)?);
    }
    Ok(())
}

/// Scheduler metadata and engine transforms share the same limits when
/// flattening arbitrary nested request token IDs.
pub(crate) fn prompt_ids(value: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
    let mut values = Vec::new();
    let mut remaining = MAX_PROMPT_NODES;
    flatten(value, &mut values, 0, &mut remaining)?;
    Ok(values)
}

fn perf_chunk(meta: &Bound<'_, PyDict>) -> PyResult<Option<(i64, i64)>> {
    let Some(v) = meta.get_item("duplex_perf_chunk")? else {
        return Ok(None);
    };
    if !(v.is_instance_of::<PyList>() || v.is_instance_of::<PyTuple>()) || v.len()? != 2 {
        return Ok(None);
    }
    let epoch = v.get_item(0)?;
    let seq = v.get_item(1)?;
    if epoch.is_instance_of::<PyBool>() || seq.is_instance_of::<PyBool>() {
        return Ok(None);
    }
    match integer(&epoch).and_then(|e| Ok((e, integer(&seq)?))) {
        Ok(pair) => Ok(Some(pair)),
        Err(err)
            if err.is_instance_of::<PyTypeError>(meta.py())
                || err.is_instance_of::<PyValueError>(meta.py()) =>
        {
            Ok(None)
        }
        Err(err) => Err(err),
    }
}

impl Schema {
    pub(super) fn full_metadata(
        &self,
        data: &Bound<'_, PyDict>,
    ) -> PyResult<(Option<Py<PyAny>>, bool)> {
        let boundary = Boundary::read(self, data, false)?;
        Ok((
            self.metadata(data, None, &boundary, true, true, None)?,
            boundary.skip,
        ))
    }

    pub(super) fn metadata(
        &self,
        data: &Bound<'_, PyDict>,
        previous: Option<&Py<PyAny>>,
        boundary: &Boundary,
        consumable: bool,
        allow_flat_length: bool,
        fallback_windows: Option<usize>,
    ) -> PyResult<Option<Py<PyAny>>> {
        let py = data.py();
        let meta = section(data, "meta")?.unwrap_or_else(|| PyDict::new(py));
        let length = match meta.get_item("next_stage_prompt_len")? {
            Some(n) if !n.is_none() => Some(n),
            _ if allow_flat_length => data.get_item("next_stage_prompt_len")?,
            _ => None,
        };
        let mut resize = match length {
            Some(n) if n.is_instance_of::<PyInt>() && n.gt(0)? => Some(n),
            _ => None,
        };
        let mut prompt = None;
        if !self.ar {
            let ids = match meta.get_item("next_stage_prompt_ids")? {
                Some(v) if !v.is_none() => Some(v),
                _ => audio(data)?,
            };
            if let Some(ids) = ids {
                prompt = Some(PyTuple::new(py, prompt_ids(&ids)?)?);
            } else if let Some(n) = fallback_windows {
                prompt = Some(PyTuple::new(py, std::iter::repeat_n(0, n))?);
            }
            if self.resumable && !consumable && (boundary.finished || boundary.segment) {
                prompt = Some(PyTuple::empty(py));
            }
        }
        let perf = perf_chunk(&meta)?;
        let mut replace = boundary.replace;
        if resize.is_none()
            && prompt.is_none()
            && perf.is_none()
            && !boundary.finished
            && !boundary.segment
            && !replace
        {
            return Ok(None);
        }
        if let Some(prior) = previous {
            if prior.getattr(py, "replace_prompt")?.is_truthy(py)? {
                replace = true;
                let original = prior.bind(py).getattr("resize_prompt_to")?;
                resize = (!original.is_none()).then_some(original);
            }
        }
        let fields = PyDict::new(py);
        fields.set_item("prompt_token_ids", prompt)?;
        fields.set_item("resize_prompt_to", resize)?;
        fields.set_item("input_terminal", boundary.finished)?;
        fields.set_item("duplex_perf_chunk", perf)?;
        fields.set_item("segment_finished", boundary.segment)?;
        fields.set_item("replace_prompt", replace)?;
        fields.set_item("skip_generation", boundary.skip)?;
        let update = self.update_type.call(py, (), Some(&fields))?;
        Ok(Some(update))
    }
}
