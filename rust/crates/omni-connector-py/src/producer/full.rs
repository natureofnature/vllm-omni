// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Accumulate full-payload rows and reconcile replayed token positions before
//! materialization. No connector calls or request-lifecycle policy live here.

use super::*;
use pyo3::types::PySlice;
use std::collections::HashSet;

fn flatten<'py>(output: &Bound<'py, PyDict>) -> PyResult<Bound<'py, PyDict>> {
    let flat = PyDict::new(output.py());
    for (key, value) in output.iter() {
        let name = key.extract::<String>()?;
        if matches!(
            name.as_str(),
            "hidden_states" | "embed" | "ids" | "codes" | "meta"
        ) {
            if let Ok(group) = value.cast::<PyDict>() {
                for (field, item) in group.iter() {
                    let field = field.extract::<String>()?;
                    if name == "hidden_states" && field == "layers" {
                        if let Ok(layers) = item.cast::<PyDict>() {
                            for (index, tensor) in layers.iter() {
                                flat.set_item(format!("hidden_states.layer_{index}"), tensor)?;
                            }
                            continue;
                        }
                    }
                    flat.set_item(format!("{name}.{field}"), item)?;
                }
                continue;
            }
        }
        flat.set_item(key, value)?;
    }
    Ok(flat)
}

pub(super) fn group<'py>(parent: &Bound<'py, PyDict>, name: &str) -> PyResult<Bound<'py, PyDict>> {
    if let Some(value) = parent.get_item(name)? {
        return Ok(value.cast_into::<PyDict>()?);
    }
    let sub = PyDict::new(parent.py());
    parent.set_item(name, &sub)?;
    Ok(sub)
}

pub(super) fn unflatten<'py>(flat: &Bound<'py, PyDict>) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(flat.py());
    for (key, value) in flat.iter() {
        let name = key.extract::<String>()?;
        let Some((kind, field)) = name.split_once('.') else {
            result.set_item(key, value)?;
            continue;
        };
        let sub = group(&result, kind)?;
        if kind == "hidden_states" {
            if let Some(layer) = field.strip_prefix("layer_") {
                let layer = layer
                    .parse::<i64>()
                    .map_err(|_| PyValueError::new_err("bad hidden layer index"))?;
                group(&sub, "layers")?.set_item(layer, value)?;
                continue;
            }
        }
        sub.set_item(field, value)?;
    }
    Ok(result)
}

enum Data {
    Last(Py<PyAny>),
    Rows {
        shape: Vec<usize>,
        chunks: Vec<Py<PyAny>>,
    },
}

#[derive(Default)]
pub(super) struct Accumulator {
    fields: HashMap<String, Data>,
    ends: HashMap<String, i64>,
}

impl Accumulator {
    pub(super) fn append(
        &mut self,
        torch: &Bound<'_, PyModule>,
        output: &Bound<'_, PyDict>,
        token_range: Option<(i64, i64)>,
        prefix_cache_keys: &HashSet<String>,
        replace_keys: &[&str],
    ) -> PyResult<()> {
        let tensor = torch.getattr("Tensor")?;
        for (key, mut value) in flatten(output)?.iter() {
            let key = key.extract::<String>()?;
            if value.is_none() {
                continue;
            }
            let shape = if value.is_instance(&tensor)? {
                value.getattr("shape")?.extract::<Vec<usize>>()?
            } else {
                Vec::new()
            };
            let rows = shape.len() >= 2 || (shape.len() == 1 && key == "meta.codec_frame_valid");
            let replace = replace_keys.contains(&key.as_str());
            if let Some((start, end)) = token_range {
                if start < 0 || end < start {
                    return Err(PyValueError::new_err("invalid full-payload token range"));
                }
                if let Some(&previous) = self.ends.get(&key) {
                    if end <= previous {
                        continue;
                    }
                    if rows && !replace {
                        // Only a cache-merged field contains rows preceding
                        // this step. Replay boundaries are independent per key.
                        let count = shape[0] as i64;
                        let row_start = if prefix_cache_keys.contains(&key) {
                            end - count
                        } else {
                            start
                        };
                        if previous > row_start {
                            if count != end - row_start {
                                return Err(PyValueError::new_err(format!(
                                    "Cannot reconcile replayed full payload {key}: {count} rows do not align with token range [{row_start}, {end})"
                                )));
                            }
                            let cut = PySlice::new(
                                output.py(),
                                (previous - row_start) as isize,
                                isize::MAX,
                                1,
                            );
                            // Own the suffix; it may otherwise pin an entire
                            // replayed prefix until the terminal arrives.
                            value = value.get_item(cut)?.call_method0("clone")?;
                        }
                    }
                }
                self.ends.insert(key.clone(), end);
            }
            if !rows {
                self.fields.insert(key, Data::Last(value.unbind()));
                continue;
            }
            if !replace {
                if let Some(Data::Rows { shape: old, chunks }) = self.fields.get_mut(&key) {
                    if old[1..] == shape[1..] {
                        chunks.push(value.unbind());
                        continue;
                    }
                }
            }
            self.fields.insert(
                key,
                Data::Rows {
                    shape,
                    chunks: vec![value.unbind()],
                },
            );
        }
        Ok(())
    }

    pub(super) fn materialize<'py>(
        self,
        torch: &Bound<'py, PyModule>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(torch.py());
        for (name, field) in self.fields {
            match field {
                Data::Last(value) => out.set_item(name, value)?,
                Data::Rows { chunks, .. } if chunks.len() == 1 => out.set_item(name, &chunks[0])?,
                Data::Rows { chunks, .. } => {
                    out.set_item(name, torch.call_method1("cat", (chunks,))?)?
                }
            }
        }
        Ok(out)
    }
}
