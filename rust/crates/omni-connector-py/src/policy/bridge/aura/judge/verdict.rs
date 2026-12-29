// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Both the duplex plugin and the engine forwarder share one last-output
//! memo on the request. Only an actual verdict evaluation enters here.

use super::*;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

static CALLS: AtomicU64 = AtomicU64::new(0);
static REJECTED: AtomicU64 = AtomicU64::new(0);
static ERRORS: AtomicU64 = AtomicU64::new(0);

#[pyfunction]
pub(super) fn aura_judge_counts() -> HashMap<&'static str, u64> {
    HashMap::from([
        ("attempts", CALLS.load(Relaxed)),
        ("rejected", REJECTED.load(Relaxed)),
        ("errors", ERRORS.load(Relaxed)),
    ])
}

#[pyfunction]
pub(super) fn aura_judge_verdict(
    spec: &Bound<'_, PyAny>,
    output: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    CALLS.fetch_add(1, Relaxed);
    let verdict = decide(spec, output);
    match verdict {
        Ok(true) => {
            REJECTED.fetch_add(1, Relaxed);
        }
        Err(_) => {
            ERRORS.fetch_add(1, Relaxed);
        }
        _ => {}
    }
    verdict
}

fn decide(spec: &Bound<'_, PyAny>, output: &Bound<'_, PyAny>) -> PyResult<bool> {
    let options = spec.getattr("options")?;
    let mut completion = attr(output, "outputs")?;
    if let Ok(rows) = completion.cast::<PyList>() {
        if !rows.is_empty() {
            completion = rows.get_item(0)?
        }
    }
    match spec.getattr("format")?.extract::<String>()?.as_str() {
        "chat_yes_no" => chat(&options, &completion),
        "laya" => scores(&options, &completion, output),
        _ => Err(PyValueError::new_err("unknown response_judge format")),
    }
}

fn chat(opts: &Bound<'_, PyAny>, completion: &Bound<'_, PyAny>) -> PyResult<bool> {
    let mut answer = String::new();
    for field in ["cumulative_text", "text"] {
        let value = attr(completion, field)?;
        if let Ok(text) = value.cast::<PyString>() {
            let value = text.to_str()?;
            if !value.is_empty() {
                answer = text::strip(value).to_uppercase();
                break;
            }
        }
    }
    let raw = opts.call_method1("get", ("reject_label", "NO"))?.str()?;
    let label = text::strip(raw.to_str()?).to_uppercase();
    let Some(suffix) = answer.strip_prefix(&label) else {
        return Ok(false);
    };
    if label.is_empty() {
        return Ok(false);
    }
    // Use the same Unicode version as the configured Python tokenizer.
    let unicode = opts.py().import("unicodedata")?;
    for c in suffix.chars() {
        let category: String = unicode.call_method1("category", (c,))?.extract()?;
        if !category.starts_with('P') {
            return Ok(false);
        }
    }
    Ok(true)
}

fn pooled<'py>(
    completion: &Bound<'py, PyAny>,
    output: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    for (owner, key) in [
        (completion, "data"),
        (output, "pooling_output"),
        (completion, "pooling_output"),
    ] {
        let item = attr(owner, key)?;
        if item.hasattr("tolist")? {
            return Ok(Some(item));
        }
    }
    let mapping = output.py().import("collections.abc")?.getattr("Mapping")?;
    for owner in [output, completion] {
        let values = attr(owner, "multimodal_output")?;
        if values.is_instance(&mapping)? {
            let mut tensors = Vec::new();
            for item in values.call_method0("values")?.try_iter()? {
                let value = item?;
                if value.hasattr("tolist")? {
                    tensors.push(value)
                }
            }
            if tensors.len() == 1 {
                return Ok(tensors.pop());
            }
        }
    }
    Ok(None)
}

fn scores<'py>(
    opts: &Bound<'py, PyAny>,
    completion: &Bound<'py, PyAny>,
    output: &Bound<'py, PyAny>,
) -> PyResult<bool> {
    let Some(logits) = pooled(completion, output)? else {
        return Ok(false);
    };
    let torch = output.py().import("torch")?;
    let mut scores = torch.call_method1("as_tensor", (logits,))?;
    if scores.call_method0("dim")?.eq(2)? && scores.getattr("shape")?.get_item(0)?.eq(1)? {
        scores = scores.get_item(0)?;
    }
    if !scores.call_method0("dim")?.eq(1)?
        || scores.getattr("dtype")?.is(torch.getattr("bool")?)
        || scores.call_method0("is_complex")?.is_truthy()?
    {
        return Ok(false);
    }
    // Keep the same f32 kernels and promotion order as the model even at
    // threshold ties. In particular f64 values may overflow on the cast.
    let scores = scores.call_method0("float")?;
    if !torch
        .call_method1("isfinite", (&scores,))?
        .call_method0("all")?
        .is_truthy()?
    {
        return Ok(false);
    }
    let probs: Vec<f64> = torch
        .call_method1("softmax", (scores, -1))?
        .call_method0("tolist")?
        .extract()?;
    let options = get(opts, "options")?;
    let labels = if options.is_truthy()? {
        options
            .try_iter()?
            .map(|k| k?.extract::<String>())
            .collect::<PyResult<Vec<_>>>()?
    } else {
        vec!["yes".to_owned(), "no".to_owned()]
    };
    if probs.len() != labels.len() {
        return Ok(false);
    }
    let first = labels
        .first()
        .ok_or_else(|| PyValueError::new_err("empty response_judge options"))?;
    let reply = opts.call_method1("get", ("reply_option", first))?;
    let items = if let Ok(keys) = reply.cast::<PyList>() {
        keys.clone()
    } else {
        PyList::new(opts.py(), [reply])?
    };
    let mut selected = Vec::new();
    for item in items.iter() {
        let raw = item.str()?;
        let name = raw.to_str()?;
        let probability = labels
            .iter()
            .position(|k| k == name)
            .and_then(|i| probs.get(i))
            .ok_or_else(|| PyValueError::new_err("unrecognized response_judge reply option"))?;
        selected.push(*probability);
    }
    // Python 3.12+ improves floating point summation. Preserve its
    // comparison at the boundary and count repeated reply keys.
    let p = opts
        .py()
        .import("builtins")?
        .call_method1("sum", (selected,))?;
    p.lt(opts.get_item("threshold")?)
}
