// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Streaming payload interpretation. Python owns tensor storage and executes
//! torch kernels; field selection, span reconciliation and retention live here.

use super::metadata::Boundary;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyInt, PyList, PySet, PyTuple, PyType};

use crate::policy::Readiness;

pub(super) struct Schema {
    readiness: Readiness,
    pub(super) ar: bool,
    pub(super) resumable: bool,
    pub(super) pending_generation: bool,
    pub(super) update_type: Py<PyAny>,
    tensor: Py<PyType>,
    cat: Py<PyAny>,
}

pub(super) struct Chunk {
    pub(super) payload: Py<PyDict>,
    pub(super) update: Option<Py<PyAny>>,
    pub(super) consumable: bool,
    pub(super) finished: bool,
    pub(super) skip: bool,
    pub(super) segment: bool,
}

pub(super) fn validate(value: Bound<'_, PyAny>) -> PyResult<Bound<'_, PyDict>> {
    let data = value.cast_into::<PyDict>()?;
    if data.is_empty() {
        return Err(PyValueError::new_err("empty stage payload after claim"));
    }
    Ok(data)
}

pub(super) fn section<'py>(
    data: &Bound<'py, PyDict>,
    key: &str,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    Ok(data
        .get_item(key)?
        .and_then(|v| v.cast_into::<PyDict>().ok()))
}

pub(super) fn audio<'py>(data: &Bound<'py, PyDict>) -> PyResult<Option<Bound<'py, PyAny>>> {
    match section(data, "codes")? {
        Some(codes) => Ok(codes.get_item("audio")?.filter(|a| !a.is_none())),
        None => Ok(None),
    }
}

fn control(section: &str, key: &str) -> bool {
    matches!(
        (section, key),
        (
            "meta",
            "is_segment_finished"
                | "replace_streaming_prompt"
                | "finished"
                | "skip_generation"
                | "override_keys"
                | "next_stage_prompt_len"
                | "left_context_size"
        ) | ("ids", "output")
            | ("embed", "decode_token_start" | "decode_token_end")
    )
}

impl Schema {
    pub(super) fn new(
        py: Python<'_>,
        ar: bool,
        resumable: bool,
        pending: bool,
        readiness: Readiness,
    ) -> PyResult<Self> {
        let torch = py.import("torch")?;
        Ok(Self {
            readiness,
            ar,
            resumable,
            pending_generation: pending && !ar,
            update_type: py
                .import("vllm_omni.outputs")?
                .getattr("SchedulingMetadataUpdate")?
                .unbind(),
            tensor: torch.getattr("Tensor")?.cast_into()?.unbind(),
            cat: torch.getattr("cat")?.unbind(),
        })
    }

    pub(super) fn is_tensor(&self, v: &Bound<'_, PyAny>) -> PyResult<bool> {
        v.is_instance(self.tensor.bind(v.py()))
    }

    fn content(&self, v: &Bound<'_, PyAny>) -> PyResult<bool> {
        if v.is_none() {
            return Ok(false);
        }
        if self.is_tensor(v)? {
            return v.call_method0("numel")?.is_truthy();
        }
        if v.is_instance_of::<PyList>()
            || v.is_instance_of::<PyTuple>()
            || v.is_instance_of::<PyDict>()
            || v.is_instance_of::<PySet>()
        {
            return Ok(v.len()? > 0);
        }
        Ok(true)
    }

    fn consumable(
        &self,
        data: &Bound<'_, PyDict>,
        codes: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        if let Some(embed) = section(data, "embed")? {
            if let Some(decode) = embed.get_item("decode")? {
                if self.is_tensor(&decode)? {
                    return decode.call_method0("numel")?.is_truthy();
                }
            }
        }
        if let Some(codes) = codes {
            if !self.is_tensor(codes)? && codes.hasattr("__len__")? {
                return Ok(codes.len()? > 0);
            }
            return self.content(codes);
        }
        for (key, value) in data {
            if let Ok(nested) = value.cast::<PyDict>() {
                let key = key.extract::<&str>()?;
                for (k, v) in nested {
                    if !control(key, k.extract::<&str>().unwrap_or("")) && self.content(&v)? {
                        return Ok(true);
                    }
                }
            } else if self.content(&value)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    // Music 3 carries the conditioning itself. Codes are optional debug
    // output. Validate an incoming span before committing any state, solely
    // from tensor metadata, and use the engine's own window budget.
    fn acoustic_windows(
        &self,
        incoming: &Bound<'_, PyDict>,
        codes: Option<&Bound<'_, PyAny>>,
        finished: bool,
    ) -> PyResult<Option<usize>> {
        let Readiness::LatentWindows(windows) = self.readiness else {
            return Ok(None);
        };
        let Some(latent) = incoming.get_item("latent")?.filter(|v| !v.is_none()) else {
            return if finished && codes.is_none() {
                Ok(None)
            } else {
                Err(PyValueError::new_err(
                    "MiniMax Music 3 missing acoustic latent",
                ))
            };
        };
        let invalid = || PyValueError::new_err("invalid MiniMax Music 3 acoustic span");
        if !self.is_tensor(&latent)? {
            return Err(invalid());
        }
        let shape = latent.getattr("shape")?.extract::<Vec<usize>>()?;
        let [n, width] = shape.as_slice() else {
            return Err(invalid());
        };
        if *n == 0 || *width != windows.features {
            return Err(invalid());
        }
        if let Some(meta) = section(incoming, "meta")? {
            if let Some(frames) = meta.get_item("codec_chunk_frames")? {
                if !frames.is_exact_instance_of::<PyInt>() || frames.extract::<usize>()? != *n {
                    return Err(invalid());
                }
            }
        }
        if let Some(codes) = codes {
            if !self.is_tensor(codes)?
                || codes.getattr("shape")?.extract::<Vec<usize>>()? != [*n, windows.codebooks]
            {
                return Err(invalid());
            }
        }
        Ok(Some(n.div_ceil(windows.hop.get())))
    }

    pub(super) fn chunk(
        &self,
        incoming: &Bound<'_, PyDict>,
        previous: Option<&Bound<'_, PyDict>>,
        previous_update: Option<&Py<PyAny>>,
    ) -> PyResult<Option<Chunk>> {
        let payload = match previous {
            Some(old) if self.ar => self.merge(old, incoming)?,
            Some(_) if matches!(self.readiness, Readiness::LatentWindows(_)) => incoming.clone(),
            Some(old) => {
                // A metadata-only generation snapshot can be followed by
                // another claim before the model has taken the cache.
                let merged = old.copy()?;
                for (key, value) in incoming {
                    merged.set_item(key, value)?;
                }
                merged
            }
            None => incoming.clone(),
        };
        // Resumable AR uses only the current chunk's meta section.
        let meta_only = self.ar && self.resumable;
        let source = if self.ar && !meta_only {
            &payload
        } else {
            incoming
        };
        let boundary = Boundary::read(self, source, self.resumable)?;
        let codes = audio(incoming)?;
        let windows = self.acoustic_windows(incoming, codes.as_ref(), boundary.finished)?;
        if windows.is_none() && !self.ar && !boundary.finished && !boundary.segment {
            let Some(codes) = &codes else { return Ok(None) };
            if !self.content(codes)? {
                return Ok(None);
            }
        }
        // Readiness depends on newly arrived rows, not what the model has
        // yet to consume from earlier chunks.
        let consumable = self.consumable(incoming, codes.as_ref())?;
        let update = self.metadata(
            source,
            previous_update,
            &boundary,
            consumable,
            !meta_only,
            windows,
        )?;
        Ok(Some(Chunk {
            payload: payload.unbind(),
            update,
            consumable,
            finished: boundary.finished,
            skip: boundary.skip,
            segment: boundary.segment,
        }))
    }

    fn append<'py>(
        &self,
        old: Option<Bound<'py, PyAny>>,
        new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if let Some(old) = old {
            if old.is_instance_of::<PyList>() && new.is_instance_of::<PyList>() {
                return old.add(new);
            }
            if self.is_tensor(&old)? && self.is_tensor(new)? {
                return self.cat.bind(new.py()).call1(((old, new),));
            }
        }
        Ok(new.clone())
    }

    fn merge<'py>(
        &self,
        old: &Bound<'py, PyDict>,
        new: &Bound<'py, PyDict>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let result = old.copy()?;
        let overrides = PySet::empty(new.py())?;
        if let Some(meta) = section(new, "meta")? {
            if let Some(keys) = meta.get_item("override_keys")? {
                for key in keys.try_iter()? {
                    let key = key?;
                    if let Ok(list) = key.cast::<PyList>() {
                        overrides.add(list.to_tuple())?;
                    } else {
                        overrides.add(key)?;
                    }
                }
            }
        }
        for (key, value) in new {
            if let Ok(nested) = value.cast::<PyDict>() {
                let name = key.extract::<&str>()?;
                let base = section(old, name)?;
                let merged = match &base {
                    Some(base) => base.copy()?,
                    None => PyDict::new(new.py()),
                };
                let span = name == "embed"
                    && !overrides.contains(("embed", "decode"))?
                    && nested.contains("decode")?
                    && self.merge_decode(&merged, nested)?;
                for (subkey, subvalue) in nested {
                    if span
                        && matches!(
                            subkey.extract::<&str>()?,
                            "decode" | "decode_token_start" | "decode_token_end"
                        )
                    {
                        continue;
                    }
                    if name == "meta" || overrides.contains((&key, &subkey))? {
                        merged.set_item(subkey, subvalue)?;
                    } else {
                        let next = self.append(merged.get_item(&subkey)?, &subvalue)?;
                        merged.set_item(subkey, next)?;
                    }
                }
                result.set_item(key, merged)?;
            } else if overrides.contains(&key)? {
                result.set_item(key, value)?;
            } else {
                let next = self.append(old.get_item(&key)?, &value)?;
                result.set_item(key, next)?;
            }
        }
        Ok(result)
    }

    fn span<'py>(
        &self,
        data: &Bound<'py, PyDict>,
    ) -> PyResult<Option<(Bound<'py, PyAny>, i64, i64)>> {
        let (Some(t), Some(start), Some(end)) = (
            data.get_item("decode")?,
            data.get_item("decode_token_start")?,
            data.get_item("decode_token_end")?,
        ) else {
            return Ok(None);
        };
        if !self.is_tensor(&t)?
            || !start.is_instance_of::<PyInt>()
            || !end.is_instance_of::<PyInt>()
        {
            return Ok(None);
        }
        let start = start.extract::<i64>()?;
        let end = end.extract::<i64>()?;
        if start < 0
            || end < start
            || end - start != t.getattr("shape")?.get_item(0)?.extract::<i64>()?
        {
            return Ok(None);
        }
        Ok(Some((t, start, end)))
    }

    fn merge_decode(&self, dst: &Bound<'_, PyDict>, src: &Bound<'_, PyDict>) -> PyResult<bool> {
        let Some((old, start, end)) = self.span(dst)? else {
            return Ok(false);
        };
        let Some((incoming, low, high)) = self.span(src)? else {
            return Ok(false);
        };
        if low > end {
            return Ok(false);
        }
        if low < end && high <= end {
            return Ok(true);
        }
        let mut tail = incoming.call_method1("to", (&old,))?;
        if low < end {
            tail = tail.call_method1("narrow", (0, end - low, high - end))?;
        }
        if start != end || low < end {
            tail = self.cat.bind(dst.py()).call1(((old, tail),))?;
        }
        dst.set_item("decode", tail)?;
        dst.set_item("decode_token_end", high)?;
        Ok(true)
    }
}

/// Copy mutable containers, never tensor storage. Rows already handed to the
/// model belong to its intermediate buffer and must not be played a second time.
pub(super) fn retain(data: &Bound<'_, PyDict>) -> PyResult<Py<PyDict>> {
    fn snapshot<'py>(
        data: &Bound<'py, PyDict>,
        parent: &str,
        depth: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let copy = PyDict::new(data.py());
        for (key, value) in data {
            let name = key.extract::<&str>().unwrap_or("");
            if depth == 1
                && matches!(
                    (parent, name),
                    (
                        "embed",
                        "decode"
                            | "decode_projection_keys"
                            | "decode_token_start"
                            | "decode_token_end"
                    ) | ("hidden_states" | "ids", "output")
                )
            {
                continue;
            }
            if let Ok(nested) = value.cast::<PyDict>() {
                let child = snapshot(nested, name, depth + 1)?;
                copy.set_item(key, child)?;
            } else if let Ok(list) = value.cast::<PyList>() {
                copy.set_item(key, list.get_slice(0, list.len()))?;
            } else {
                copy.set_item(key, value)?;
            }
        }
        Ok(copy)
    }
    Ok(snapshot(data, "", 0)?.unbind())
}
