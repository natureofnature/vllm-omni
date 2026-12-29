// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! The template is model-specific, so each budget check measures a real
//! rendering. Dropping a summary gives recent Q&A another chance to fit.

use super::*;
use pyo3::types::PySet;

fn message<'py, T: IntoPyObject<'py>>(
    py: Python<'py>,
    role: &str,
    content: T,
) -> PyResult<Bound<'py, PyDict>> {
    let row = PyDict::new(py);
    row.set_item("role", role)?;
    row.set_item("content", content)?;
    Ok(row)
}

fn block<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyDict>> {
    let part = PyDict::new(py);
    part.set_item("type", "text")?;
    part.set_item("text", text)?;
    Ok(part)
}

#[derive(Default)]
struct Trim {
    history: usize,
    summary: bool,
    visual: usize,
    image: usize,
    restore: bool,
}

impl<'py> Memory<'py> {
    fn prefix(&self, headers: &Headers, trim: &Trim) -> String {
        let mut lines = Vec::new();
        let visible = &self.visuals[trim.visual..];
        if !visible.is_empty() {
            lines.push(format!("{}{}", headers.video, visible.join("\n\n")))
        }
        if !trim.summary && !self.summary.is_empty() {
            lines.push(format!("{}{}", headers.history, self.summary))
        }
        lines.join("\n\n")
    }

    fn messages(
        &self,
        headers: &Headers,
        query: &str,
        delegate: &Bound<'py, PyAny>,
        trim: &Trim,
    ) -> PyResult<Bound<'py, PyList>> {
        let py = delegate.py();
        let messages = PyList::new(py, [message(py, "system", &self.system)?])?;
        let memory = self.prefix(headers, trim);
        for prefix in [&memory, &self.instruction] {
            if !prefix.is_empty() {
                messages.append(message(py, "user", prefix)?)?
            }
        }

        let content = PyList::empty(py);
        if delegate.is_truthy()? {
            content.append(block(py, delegate.cast::<PyString>()?.to_str()?)?)?
        }
        let observation = if query.is_empty() {
            "Observe the current scene and choose whether to speak or stay silent."
        } else {
            query
        };
        content.append(block(py, observation)?)?;
        let history = PyList::new(py, &self.history[trim.history..])?;
        if let Some(working) = &self.working {
            let staged = working.call_method0("copy")?.cast_into::<PyList>()?;
            let last = staged.call_method0("pop")?.cast_into::<PyDict>()?.copy()?;
            content.call_method1("extend", (get(&last, "content")?,))?;
            last.set_item("content", content)?;
            staged.append(last)?;
            let flags = PyDict::new(py);
            flags.set_item("history_query_headers", false)?;
            let turns = py.import(MODEL)?.call_method(
                "interleave_history",
                (history, staged, PySet::empty(py)?),
                Some(&flags),
            )?;
            messages.call_method1("extend", (turns,))?;
        } else {
            for _ in trim.image..self.images.len() {
                let image = PyDict::new(py);
                image.set_item("type", "image")?;
                content.append(image)?;
            }
            messages.call_method1("extend", (history,))?;
            messages.append(message(py, "user", content)?)?;
        }
        Ok(messages)
    }

    pub(super) fn fit(
        &self,
        processor: &Bound<'py, PyAny>,
        headers: &Headers,
        query: &str,
        delegate: &Bound<'py, PyAny>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyList>)> {
        let py = processor.py();
        let mut trim = Trim::default();
        let config = PyDict::new(py);
        config.set_item("tokenize", false)?;
        config.set_item("add_generation_prompt", true)?;
        // Keep the arithmetic exact for arbitrary-size integer metadata.
        let mut tokens = py
            .import("builtins")?
            .call_method1("sum", (PyList::new(py, &self.counts)?,))?;
        loop {
            let messages = self.messages(headers, query, delegate, &trim)?;
            let rendered =
                processor.call_method("apply_chat_template", (messages,), Some(&config))?;
            let kw = PyDict::new(py);
            kw.set_item("text", PyList::new(py, [&rendered])?)?;
            let ids = processor
                .call_method("tokenizer", (), Some(&kw))?
                .get_item("input_ids")?
                .get_item(0)?;
            let cost = tokens
                .add(ids.len()?)?
                .sub(self.images.len() - trim.image)?;
            if cost.le(&self.limit)? {
                if trim.restore {
                    trim.history = 0;
                    trim.restore = false;
                    continue;
                }
                return Ok((rendered, PyList::new(py, &self.images[trim.image..])?));
            }
            if trim.history < self.history.len() {
                trim.history += 1;
                while let Some(item) = self.history.get(trim.history) {
                    if !get(item, "role")?.eq("assistant")? {
                        break;
                    }
                    trim.history += 1;
                }
            } else if !trim.summary && !self.summary.is_empty() {
                trim.summary = true;
                trim.restore = true;
            } else if trim.visual < self.visuals.len() {
                trim.visual += 1;
                trim.restore = true;
            } else if self.images.len() - trim.image > 1 {
                if let Some(working) = &self.working {
                    py.import(MODEL)?
                        .call_method1("drop_oldest_visual_frame", (working,))?;
                }
                tokens = tokens.sub(&self.counts[trim.image])?;
                trim.image += 1;
            } else {
                return Err(client_error(
                    py,
                    "JoyAI instruction and current observation exceed the context budget",
                ));
            }
        }
    }
}
