// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! The configured tokenizer performs vocabulary decoding. Rust selects
//! the exact token ranges and owns the incremental decoder lifetime.

use super::*;

fn text(decode: &Bound<'_, PyAny>, ids: &[i64]) -> PyResult<String> {
    let py = decode.py();
    let options = PyDict::new(py);
    options.set_item("skip_special_tokens", true)?;
    let value = match decode.call((ids,), Some(&options)) {
        Err(error) if error.is_instance_of::<PyTypeError>(py) => decode.call1((ids,))?,
        result => result?,
    };
    Ok(value.str()?.to_str()?.to_owned())
}

fn tagged(decode: &Bound<'_, PyAny>, ids: &[i64], tokens: Option<&Special>) -> PyResult<String> {
    let mut start = 0;
    let mut output = String::new();
    if let Some(special) = tokens {
        for (index, &id) in ids.iter().enumerate() {
            let tag = if special.close == Some(id) {
                "</delegate>"
            } else if special.open == Some(id) {
                "<delegate>"
            } else {
                continue;
            };
            if index > start {
                output.push_str(&text(decode, &ids[start..index])?)
            }
            output.push_str(tag);
            start = index + 1;
        }
    }
    if start < ids.len() {
        output.push_str(&text(decode, &ids[start..])?)
    }
    Ok(output)
}

pub(super) fn decode(
    tx: &mut Transaction<'_>,
    ids: &[i64],
    special: Option<&Special>,
    incremental: bool,
) -> PyResult<Option<String>> {
    let decode = attr(tx.context(), "source_token_decoder")?;
    if !decode.is_callable() {
        return Ok(None);
    }
    let py = decode.py();
    tx.check()?;
    if incremental && tx.cursor.is_some() {
        let owner = attr(&decode, "__self__")?;
        let backend = if owner.hasattr("backend_tokenizer")? {
            owner.getattr("backend_tokenizer")?
        } else {
            owner
        };
        let tokenizers = py.import("tokenizers")?;
        if backend.is_instance(&tokenizers.getattr("Tokenizer")?)? {
            let decoder = match tx.cursor.as_ref().and_then(|state| state.decoder.as_ref()) {
                Some(committed) => {
                    let prior = committed.bind(py);
                    let copy = prior.call_method0("__copy__").map_err(|_| {
                        PyRuntimeError::new_err(
                            "MiniCPM-o 5.5 requires independent DecodeStream copies",
                        )
                    })?;
                    if copy.is(prior) {
                        return Err(PyRuntimeError::new_err(
                            "MiniCPM-o 5.5 requires independent DecodeStream copies",
                        ));
                    }
                    copy
                }
                None => {
                    let kw = PyDict::new(py);
                    kw.set_item("skip_special_tokens", true)?;
                    py.import("tokenizers.decoders")?
                        .getattr("DecodeStream")?
                        .call((), Some(&kw))?
                }
            };
            let mut output = String::new();
            for &id in ids {
                let text = decoder.call_method1("step", (&backend, id))?;
                if !text.is_none() {
                    output.push_str(text.extract::<&str>()?)
                }
            }
            tx.check()?;
            if let Some(state) = tx.cursor.as_mut() {
                state.decoder = Some(decoder.unbind())
            }
            return Ok(Some(output));
        }
    }
    let outcome = tagged(&decode, ids, special);
    tx.check()?;
    match outcome {
        Err(err) if err.is_instance_of::<PyException>(py) => {
            py.import("logging")?
                .call_method1("getLogger", ("vllm_omni.rust_full.minicpm",))?
                .call_method1("error", ("Failed to decode MiniCPM-o duplex token delta",))?;
            Ok(Some(String::new()))
        }
        other => other.map(Some),
    }
}

pub(super) fn sentence(tail: &str) -> bool {
    let end = tail
        .trim_end()
        .trim_end_matches(|c| "\"'”’」』）)】".contains(c));
    end.chars()
        .next_back()
        .is_some_and(|c| "。！？.!?…".contains(c))
}
