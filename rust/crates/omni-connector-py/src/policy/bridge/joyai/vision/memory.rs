// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Validate client metadata before processor construction. Keep the image
//! objects themselves, but never trim the caller's lists or working turns.

use super::*;

const BAD_CONTEXT: &str =
    "joyai_prompt_context requires a string system and a history of user/assistant text messages";
const BAD_BUDGET: &str = "joyai_prompt_budget must be a positive integer";
const BAD_COUNTS: &str = "joyai_image_token_counts must contain one non-negative integer per image";

pub(super) struct Memory<'py> {
    pub system: String,
    pub history: Vec<Bound<'py, PyDict>>,
    pub instruction: String,
    pub summary: String,
    pub visuals: Vec<String>,
    pub images: Vec<Bound<'py, PyAny>>,
    pub counts: Vec<Bound<'py, PyAny>>,
    pub limit: Bound<'py, PyAny>,
    pub working: Option<Bound<'py, PyList>>,
}

fn text(raw: &Bound<'_, PyDict>, key: &str) -> PyResult<String> {
    if let Some(value) = raw.get_item(key)? {
        if let Ok(text) = value.cast::<PyString>() {
            return Ok(text.to_str()?.to_owned());
        }
    } else if key != "system" {
        return Ok(String::new());
    }
    Err(client_error(raw.py(), BAD_CONTEXT))
}

fn history<'py>(raw: &Bound<'py, PyDict>) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let bad = || client_error(raw.py(), BAD_CONTEXT);
    let values = get(raw, "history")?;
    let rows = values.cast::<PyList>().map_err(|_| bad())?;
    let mut copied = Vec::with_capacity(rows.len());
    for row in rows.iter() {
        let message = row.cast::<PyDict>().map_err(|_| bad())?;
        let role = get(message, "role")?;
        if !role.is_instance_of::<PyString>()
            || !(role.eq("user")? || role.eq("assistant")?)
            || !get(message, "content")?.is_instance_of::<PyString>()
        {
            return Err(bad());
        }
        copied.push(message.copy()?);
    }
    Ok(copied)
}

fn working<'py>(
    messages: &Bound<'py, PyAny>,
    history: &[Bound<'py, PyDict>],
    count: usize,
) -> PyResult<Bound<'py, PyList>> {
    let py = messages.py();
    py.import(MODEL)?.call_method1(
        "validate_working_messages",
        (messages, PyList::new(py, history)?, count),
    )?;
    let copied = PyList::empty(py);
    for message in messages.cast::<PyList>()?.iter() {
        let row = message.cast::<PyDict>()?.copy()?;
        if let Ok(parts) = get(&row, "content")?.cast_into::<PyList>() {
            let content = PyList::empty(py);
            for part in parts.iter() {
                content.append(part.cast::<PyDict>()?.copy()?)?
            }
            row.set_item("content", content)?;
        }
        copied.append(row)?;
    }
    Ok(copied)
}

impl<'py> Memory<'py> {
    pub(super) fn validate(
        ctx: &Bound<'py, PyAny>,
        info: &Bound<'py, PyDict>,
        mm: &Bound<'py, PyDict>,
    ) -> PyResult<Self> {
        let py = info.py();
        let invalid = || client_error(py, BAD_CONTEXT);
        let raw = ctx.cast::<PyDict>().map_err(|_| invalid())?;
        let system = text(raw, "system")?;
        let instruction = text(raw, "instruction")?;
        let summary = text(raw, "summary")?;
        let history = history(raw)?;
        let mut visuals = Vec::new();
        if let Some(blocks) = raw.get_item("visual_summaries")? {
            for item in blocks.cast::<PyList>().map_err(|_| invalid())?.iter() {
                visuals.push(
                    item.cast::<PyString>()
                        .map_err(|_| invalid())?
                        .to_str()?
                        .to_owned(),
                );
            }
        }
        let limit = get(info, "joyai_prompt_budget")?;
        if !limit.is_exact_instance_of::<PyInt>() || limit.le(0)? {
            return Err(client_error(py, BAD_BUDGET));
        }
        let bad = || client_error(py, BAD_COUNTS);
        let images = match mm.get_item("image")? {
            Some(value) => value.cast_into::<PyList>().map_err(|_| bad())?,
            None => PyList::empty(py),
        };
        let counts = get(info, "joyai_image_token_counts")?
            .cast_into::<PyList>()
            .map_err(|_| bad())?;
        if counts.len() != images.len() {
            return Err(bad());
        }
        for count in counts.iter() {
            if !count.is_exact_instance_of::<PyInt>() || count.lt(0)? {
                return Err(bad());
            }
        }
        let working = raw
            .get_item("working_messages")?
            .map(|messages| working(&messages, &history, images.len()))
            .transpose()?;
        Ok(Self {
            system,
            instruction,
            summary,
            history,
            visuals,
            limit,
            working,
            images: images.iter().collect(),
            counts: counts.iter().collect(),
        })
    }
}
