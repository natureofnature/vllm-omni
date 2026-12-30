// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! CPU token snapshots and tokenizer-defined unit boundaries.

use super::*;

pub(super) fn flat(value: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
    cpu(value)?
        .call_method1("reshape", (-1,))?
        .call_method0("long")?
        .call_method0("tolist")?
        .extract()
}

fn coerce(value: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
    if value.hasattr("detach")? {
        return flat(value);
    }
    let mut ids = value.clone();
    if ids.is_instance_of::<PyList>()
        && !ids.is_empty()?
        && ids.get_item(0)?.is_instance_of::<PyList>()
    {
        ids = ids.get_item(0)?;
    }
    if !ids.is_instance_of::<PyList>() && !ids.is_instance_of::<PyTuple>() {
        return Ok(Vec::new());
    }
    if let Ok(values) = ids.extract::<Vec<i64>>() {
        return Ok(values);
    }
    let py = ids.py();
    let convert = py.import("builtins")?.getattr("int")?;
    let mut values = Vec::with_capacity(ids.len()?);
    for item in ids.try_iter()? {
        match convert.call1((item?,)) {
            Err(e)
                if e.is_instance_of::<PyTypeError>(py) || e.is_instance_of::<PyValueError>(py) =>
            {
                return Ok(Vec::new())
            }
            value => values.push(value?.extract()?),
        }
    }
    Ok(values)
}

pub(super) fn prompt(
    mm: &Bound<'_, PyAny>,
    source: &Bound<'_, PyAny>,
) -> PyResult<(bool, Vec<i64>)> {
    let packed = get(mm, "duplex_prompt_token_ids")?;
    let legacy = get(mm, "ids.prompt")?;
    let duplex = !packed.is_none() || !legacy.is_none();
    let mut ids = if let Ok(bytes) = packed.cast::<PyBytes>() {
        let (chunks, remainder) = bytes.as_bytes().as_chunks::<4>();
        if !remainder.is_empty() {
            return Err(PyValueError::new_err(
                "Invalid MiniCPM-o duplex prompt token snapshot",
            ));
        }
        chunks
            .iter()
            .map(|word| i64::from(i32::from_le_bytes(*word)))
            .collect()
    } else {
        coerce(&packed)?
    };
    if ids.is_empty() {
        ids = coerce(&legacy)?
    }
    if ids.is_empty() {
        ids = source.getattr("prompt_token_ids")?.extract()?
    }
    Ok((duplex, ids))
}

pub(super) fn output(value: &Bound<'_, PyAny>, live: bool) -> PyResult<Vec<i64>> {
    let mut ids = attr(value, "token_ids")?;
    let all = attr(value, "cumulative_token_ids")?;
    if !all.is_none() && (live || ids.is_none() || all.len()? > ids.len()?) {
        ids = all
    }
    if ids.is_none() {
        Ok(Vec::new())
    } else {
        ids.extract()
    }
}

#[derive(Default)]
pub(super) struct Special {
    pub bos: Option<i64>,
    pub eos: Option<i64>,
    pub pad: Option<i64>,
    pub listen: Option<i64>,
    pub turn_end: Option<i64>,
    pub chunk: Option<i64>,
    pub tts_chunk: Option<i64>,
    pub unit: Option<i64>,
    pub unit_end: Option<i64>,
    pub delegate: Option<i64>,
    pub open: Option<i64>,
    pub close: Option<i64>,
    pub tools: Option<i64>,
    pub spoken_end: Option<i64>,
    pub nonspoken_end: Option<i64>,
}

impl Special {
    pub fn read(mm: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mut out = Self::default();
        for (source, dotted) in [
            (get(mm, "special_token_ids")?, false),
            (get(mm, "meta")?, false),
            (mm.clone(), true),
        ] {
            if !dotted && !source.is_instance_of::<PyDict>() {
                continue;
            }
            let items = source.call_method0("items")?;
            for item in items.try_iter()? {
                let item = item?;
                let key = item.get_item(0)?;
                let Ok(name) = key.cast::<PyString>() else {
                    continue;
                };
                let mut name = name.to_str()?;
                if dotted {
                    let Some(tail) = name.strip_prefix("meta.") else {
                        continue;
                    };
                    name = tail;
                }
                let dest = match name {
                    "tts_bos_token_id" => &mut out.bos,
                    "tts_eos_token_id" => &mut out.eos,
                    "tts_pad_token_id" => &mut out.pad,
                    "listen_token_id" => &mut out.listen,
                    "turn_eos_token_id" => &mut out.turn_end,
                    "chunk_eos_token_id" => &mut out.chunk,
                    "chunk_tts_eos_token_id" => &mut out.tts_chunk,
                    "unit_token_id" => &mut out.unit,
                    "unit_end_token_id" => &mut out.unit_end,
                    "delegate_token_id" => &mut out.delegate,
                    "delegate_open_token_id" => &mut out.open,
                    "delegate_close_token_id" => &mut out.close,
                    "duplex_tools_enabled" => &mut out.tools,
                    "spoken_end_token_id" => &mut out.spoken_end,
                    "non_spoken_end_token_id" => &mut out.nonspoken_end,
                    _ => continue,
                };
                if let Some(id) = metadata::scalar(&item.get_item(1)?)?.filter(|v| *v >= 0) {
                    *dest = Some(id)
                }
            }
        }
        Ok(out)
    }

    pub fn chunk_end(&self, id: i64) -> bool {
        self.chunk == Some(id) || self.tts_chunk == Some(id)
    }
    pub fn boundary(&self, id: i64, aligned: bool) -> bool {
        self.chunk_end(id)
            || [self.eos, self.listen, self.unit, self.unit_end].contains(&Some(id))
            || (!aligned && self.pad == Some(id))
    }
    pub fn controls(&self, ids: &[i64]) -> bool {
        ids.iter()
            .all(|&id| self.boundary(id, false) || self.turn_end == Some(id))
    }
    pub fn delegation(&self) -> bool {
        self.open.is_some() && self.close.is_some()
    }
    pub fn spoken<'a>(&self, ids: &'a [i64]) -> PyResult<&'a [i64]> {
        if ids.is_empty() || self.tools == Some(0) {
            return Ok(ids);
        }
        let (Some(stop), Some(end)) = (self.nonspoken_end, self.spoken_end) else {
            return Err(PyValueError::new_err(
                "Incomplete MiniCPM-o 5.5 spoken slot metadata",
            ));
        };
        if self.tools.is_none() && !ids.contains(&stop) && !ids.contains(&end) {
            return Ok(ids);
        }
        // Only the last completed tool unit's spoken slot is public.
        let invalid = || PyValueError::new_err("Missing MiniCPM-o 5.5 spoken slot boundary");
        if ids.last() != Some(&stop) {
            return Err(invalid());
        }
        let start = ids[..ids.len() - 1]
            .iter()
            .rposition(|&id| id == stop)
            .map_or(0, |at| at + 1);
        let tail = &ids[start..];
        let count = tail
            .iter()
            .position(|&id| id == end)
            .filter(|&n| n > 0)
            .ok_or_else(invalid)?;
        Ok(&tail[..count])
    }
}
