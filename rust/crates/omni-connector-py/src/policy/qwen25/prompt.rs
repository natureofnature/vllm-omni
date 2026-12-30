// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Prompt sizing and speaker handoff are stateless. Media follows the
//! request ID map, while voice selection follows the original batch slots.

use super::*;
use crate::policy::bridge::context::{Call, EngineProcessor};

fn voice<'py>(prompt: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyDict>>> {
    let py = prompt.py();
    if !(prompt.is_instance_of::<PyDict>()
        || prompt.is_instance(&py.import("collections.abc")?.getattr("Mapping")?)?)
    {
        return Ok(None);
    }
    let info = get(prompt, "additional_information")?;
    if let Ok(info) = info.cast::<PyDict>() {
        if let Ok(values) = get(info, "speaker")?.cast::<PyList>() {
            if !values.is_empty() {
                let data = PyDict::new(py);
                data.set_item("speaker", values)?;
                return Ok(Some(data));
            }
        }
    }
    Ok(None)
}

impl EngineProcessor for Source {
    fn call<'py>(&self, input: Call<'_, 'py>) -> PyResult<Bound<'py, PyList>> {
        let py = input.sources.py();
        let observed = input.sources.try_iter()?.collect::<PyResult<Vec<_>>>()?;
        let item = input
            .prompt
            .cloned()
            .unwrap_or_else(|| py.None().into_bound(py));
        let list = item.cast::<PyList>().ok();
        let mut media = None;
        if matches!(self, Self::Thinker) {
            // A scalar thinker prompt belongs to the first row only. The
            // control eagerly reads p.get even with media disabled.
            let mapping = PyDict::new(py);
            for (i, source) in observed
                .iter()
                .enumerate()
                .take(list.map_or(1, |p| p.len()))
            {
                let p = match list {
                    Some(values) => values.get_item(i)?,
                    None => item.clone(),
                };
                mapping.set_item(
                    source.getattr("request_id")?,
                    p.call_method1("get", ("multi_modal_data", py.None()))?,
                )?;
            }
            if input.multimodal {
                media = Some(mapping);
            }
        }
        let result = PyList::empty(py);
        for (i, source) in observed.iter().enumerate() {
            let tokens = match self {
                Self::Thinker => {
                    let mut prompt = vec![PAD; source.getattr("prompt_token_ids")?.len()? + 2];
                    prompt[0] = START;
                    let end = prompt.len() - 1;
                    prompt[end] = END;
                    prompt
                }
                Self::Talker => {
                    let output = source.getattr("outputs")?.get_item(0)?;
                    let tokens = output
                        .getattr("cumulative_token_ids")?
                        .try_iter()?
                        .map(|id| id?.extract::<i64>())
                        .collect::<PyResult<Vec<_>>>()?;
                    let length = codec(&tokens).len();
                    if length == 0 {
                        continue;
                    }
                    vec![0; length]
                }
            };

            let selected = match list {
                Some(values) if i < values.len() => values.get_item(i)?,
                None if i == 0 || matches!(self, Self::Talker) => item.clone(),
                _ => py.None().into_bound(py),
            };
            let row = PyDict::new(py);
            row.set_item("prompt_token_ids", tokens)?;
            row.set_item("additional_information", voice(&selected)?)?;
            let data = match &media {
                Some(info) => info.as_any().get_item(source.getattr("request_id")?)?,
                None => py.None().into_bound(py),
            };
            row.set_item("multi_modal_data", data)?;
            row.set_item("mm_processor_kwargs", py.None())?;
            result.append(row)?;
        }
        Ok(result)
    }
}
