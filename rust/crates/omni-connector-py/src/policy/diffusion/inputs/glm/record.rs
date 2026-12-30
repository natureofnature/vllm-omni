// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Reusable, data-only evidence for public GLM run() handoffs. Neither the
//! original stream ID nor a provider capability is sent. This record detects
//! inconsistent edits. The caller owns both halves of a replay.
use super::*;
use pyo3::types::PyBytes;
use sha2::{Digest, Sha256};

const ANCHOR: &str = "_glm_source";
const VERSION: u8 = 1;
const ROUTE: &[u8] = b"omni:glm_image.ar2diffusion:0>1:canonical-rgb-v1";

fn hash(prompt: &Bound<'_, PyDict>, anchor: &[u8]) -> PyResult<[u8; 32]> {
    let mut hash = Sha256::new();
    hash.update(ROUTE);
    hash.update(anchor);
    let extra = get(prompt, "extra")?;
    let values = get(&extra, "source_image_fingerprints")?;
    let rows = if values.is_none() {
        Vec::new()
    } else {
        values.extract::<Vec<[u8; 32]>>()?
    };
    hash.update([u8::from(!rows.is_empty())]);
    hash.update((rows.len() as u64).to_be_bytes());
    for digest in rows {
        hash.update(digest);
    }
    let ids = get(&extra, "prior_token_ids")?;
    if ids.getattr("ndim")?.extract::<usize>()? != 1 {
        return Err(bad("GLM generated prior must be one-dimensional"));
    }
    let h = get(prompt, "height")?.extract::<u64>()?;
    let w = get(prompt, "width")?.extract::<u64>()?;
    hash.update(h.to_be_bytes());
    hash.update(w.to_be_bytes());
    hash.update((ids.len()? as u64).to_be_bytes());
    hash.update(images::fingerprint(&ids)?);
    Ok(hash.finalize().into())
}

pub(in crate::policy) fn seal<'py>(
    prompt: &Bound<'py, PyDict>,
    request: &str,
    stream: &str,
) -> PyResult<Bound<'py, PyBytes>> {
    let mut source = Sha256::new();
    source.update(ROUTE);
    source.update((request.len() as u64).to_be_bytes());
    source.update(request.as_bytes());
    source.update(stream.as_bytes());
    let anchor = source.finalize();
    let mut bytes = vec![VERSION];
    bytes.extend_from_slice(&anchor);
    bytes.extend_from_slice(&hash(prompt, &anchor)?);
    get(prompt, "extra")?.set_item(ANCHOR, PyBytes::new(prompt.py(), &anchor))?;
    Ok(PyBytes::new(prompt.py(), &bytes))
}

/// Preserve only the generated conditioning fields. Tensors and pixels
/// must belong to the checked snapshot before the submitter awaits a rank.
pub(in crate::policy) fn resume<'py>(
    raw: &Bound<'py, PyDict>,
    original: &Bound<'py, PyAny>,
    sampling: &Bound<'py, PyAny>,
    record: &Bound<'py, PyBytes>,
) -> PyResult<Bound<'py, PyDict>> {
    let py = raw.py();
    let bytes = record.as_bytes();
    let from = get(raw, "extra")?.cast_into::<PyDict>()?;
    for key in raw.keys().iter() {
        let name = key.extract::<&str>()?;
        if !matches!(
            name,
            "prompt" | "height" | "width" | "extra" | "multi_modal_data"
        ) && !FORWARDED_OPTIONS.contains(&name)
        {
            return Err(bad("unexpected GLM handoff field"));
        }
    }
    for key in from.keys().iter() {
        if !matches!(
            key.extract::<&str>()?,
            ANCHOR
                | "prior_token_ids"
                | "prior_token_image_ids"
                | "prior_image_grids"
                | "prior_image_fingerprints"
                | "source_image_fingerprints"
        ) {
            return Err(bad("unexpected GLM conditioning field"));
        }
    }
    if bytes.len() != 65
        || bytes[0] != VERSION
        || get(&from, ANCHOR)?.cast::<PyBytes>()?.as_bytes() != &bytes[1..33]
    {
        return Err(bad("missing or mismatched GLM source admission"));
    }
    let prompt = PyDict::new(py);
    let extra = PyDict::new(py);
    for key in ["prompt", "height", "width"] {
        prompt.set_item(key, get(raw, key)?)?;
    }
    // These generation settings may be edited between stages. Snapshot
    // the same public fields as the direct model input builder.
    forward_options(raw, &prompt)?;
    prompt.set_item("extra", &extra)?;
    extra.set_item(
        "prior_token_ids",
        get(&from, "prior_token_ids")?.call_method0("clone")?,
    )?;
    let priors = get(&from, "prior_token_image_ids")?;
    if !priors.is_none() {
        let copies = priors
            .cast::<PyList>()?
            .iter()
            .map(|v| v.call_method0("clone"))
            .collect::<PyResult<Vec<_>>>()?;
        extra.set_item("prior_token_image_ids", copies)?;
    }
    for key in [
        "prior_image_grids",
        "prior_image_fingerprints",
        "source_image_fingerprints",
    ] {
        if let Some(value) = from.get_item(key)? {
            extra.set_item(key, value.extract::<Vec<Vec<usize>>>()?)?;
        }
    }
    let media = get(raw, "multi_modal_data")?;
    if !media.is_none() {
        let fields = media.cast::<PyDict>()?;
        if fields.len() != 1 || !fields.contains("image")? {
            return Err(bad("invalid GLM source fields"));
        }
        let image = get(&media, "image")?;
        let out = PyDict::new(py);
        if let Ok(rows) = image.cast::<PyList>() {
            out.set_item(
                "image",
                rows.iter()
                    .map(|v| v.call_method0("copy"))
                    .collect::<PyResult<Vec<_>>>()?,
            )?;
        } else {
            out.set_item("image", image.call_method0("copy")?)?;
        }
        prompt.set_item("multi_modal_data", out)?;
    }
    images::GlmImagePriors::sizes(&prompt, sampling, Some(original))?;
    if hash(&prompt, &bytes[1..33])? != bytes[33..] {
        return Err(bad(
            "GLM source record does not match its conditioning data",
        ));
    }
    Ok(prompt)
}
