// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Build a text or option-scoring prompt from the deployed JudgeSpec.

use super::*;
use crate::policy::bridge::models::as_int;

fn template(value: &Bound<'_, PyAny>, transcript: &str) -> PyResult<String> {
    let keys = PyDict::new(value.py());
    keys.set_item("transcript", transcript)?;
    value
        .str()?
        .call_method("format", (), Some(&keys))?
        .extract()
}

fn chat<'py>(
    tok: &Bound<'py, PyAny>,
    options: &Bound<'py, PyAny>,
    transcript: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let py = tok.py();
    let defaults = py.import(JUDGE)?;
    let system = options.call_method1(
        "get",
        (
            "system_prompt",
            defaults.getattr("DEFAULT_CHAT_SYSTEM_PROMPT")?,
        ),
    )?;
    let query = options.call_method1(
        "get",
        (
            "user_template",
            defaults.getattr("DEFAULT_CHAT_USER_TEMPLATE")?,
        ),
    )?;
    let user = template(&query, transcript)?;
    let messages = PyList::empty(py);
    for (role, content) in [
        ("system", system.str()?),
        ("user", PyString::new(py, &user)),
    ] {
        let message = PyDict::new(py);
        message.set_item("role", role)?;
        message.set_item("content", content)?;
        messages.append(message)?;
    }
    let kw = PyDict::new(py);
    kw.set_item("tokenize", false)?;
    kw.set_item("add_generation_prompt", true)?;
    kw.set_item("enable_thinking", false)?;
    let out = PyDict::new(py);
    out.set_item(
        "prompt",
        tok.call_method("apply_chat_template", (messages,), Some(&kw))?,
    )?;
    Ok(out)
}

fn layout(options: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    let table = get(options, "options")?;
    if !table.is_truthy()? {
        return Ok(vec![
            "yes: a reply is needed".to_owned(),
            "no: no reply is needed".to_owned(),
        ]);
    }
    table
        .call_method0("items")?
        .try_iter()?
        .map(|pair| {
            let (label, detail): (String, Bound<'_, PyAny>) = pair?.extract()?;
            if detail.is_truthy()? {
                Ok(format!("{label}: {}", detail.str()?.to_str()?))
            } else {
                Ok(label)
            }
        })
        .collect()
}

// The model scores the mask tokens in the same order as the configured
// option map, with a separate header and total sequence budget.
fn laya<'py>(
    tok: &Bound<'py, PyAny>,
    opts: &Bound<'py, PyAny>,
    transcript: &str,
    config: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let py = tok.py();
    let kind: String = py
        .import("vllm_omni.model_executor.models.response_judge.config")?
        .call_method1("laya_question_type", (config.getattr("hf_config")?,))?
        .extract()?;
    let limit = |key: &str, default: i64| -> PyResult<i64> {
        as_int(&opts.call_method1("get", (key, default))?)?.extract()
    };
    let max = limit("max_len", 1024)?;
    let head = limit("head_max_len", 256)?;
    let kw = PyDict::new(py);
    kw.set_item("add_special_tokens", false)?;
    let encode = |text: String| -> PyResult<Vec<i64>> {
        tok.call_method("encode", (text,), Some(&kw))?.extract()
    };
    let mask: String = tok.getattr("mask_token")?.extract()?;
    let mask_id: i64 = tok.getattr("mask_token_id")?.extract()?;
    let sep: i64 = tok.getattr("sep_token_id")?.extract()?;
    let mut ids = vec![tok.getattr("cls_token_id")?.extract::<i64>()?];
    let instructions = opts
        .call_method1("get", ("instructions", ""))?
        .str()?
        .to_str()?
        .replace(&mask, " ");
    let title = encode(format!("{kind} question: {instructions}"))?;
    let mut options = Vec::new();
    for label in layout(opts)? {
        let tokens = encode(format!(" {}", label.replace(&mask, " ")))?;
        let mut choice = vec![mask_id];
        choice.extend(tokens.into_iter().take(48));
        options.push(choice);
    }
    let remaining = |options: &[Vec<i64>]| {
        head.saturating_sub(options.iter().map(Vec::len).sum::<usize>() as i64)
    };
    if remaining(&options) < 16 {
        let per = (head.saturating_sub(16) / options.len().max(1) as i64).max(4) as usize;
        for option in &mut options {
            option.truncate(per)
        }
    }
    ids.extend(title.into_iter().take(remaining(&options).max(8) as usize));
    ids.push(sep);
    ids.extend(options.into_iter().flatten());
    ids.push(sep);
    let state = template(
        &opts.call_method1("get", ("state_template", "{transcript}"))?,
        transcript,
    )?;
    let room = (max.max(0) as usize).saturating_sub(ids.len() + 1);
    ids.extend(encode(state.replace(&mask, " "))?.into_iter().take(room));
    ids.push(sep);
    let count = if max >= 0 {
        max as usize
    } else {
        ids.len().saturating_sub(max.unsigned_abs() as usize)
    };
    ids.truncate(count);
    let out = PyDict::new(py);
    out.set_item("prompt_token_ids", ids)?;
    Ok(out)
}

pub(super) fn build<'py>(
    spec: &Bound<'py, PyAny>,
    transcript: &str,
    config: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let tok = config
        .py()
        .import("vllm.tokenizers")?
        .call_method1("cached_tokenizer_from_config", (config,))?;
    let options = spec.getattr("options")?;
    match spec.getattr("format")?.extract::<String>()?.as_str() {
        "chat_yes_no" => chat(&tok, &options, transcript),
        "laya" => laya(&tok, &options, transcript, config),
        _ => Err(PyValueError::new_err("unknown response_judge format")),
    }
}
