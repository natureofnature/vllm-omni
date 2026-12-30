// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use super::*;
use pyo3::exceptions::PyZeroDivisionError;

fn size(
    call: Call<'_, '_>,
    prompt: &Bound<'_, PyDict>,
    field: &str,
    option: &str,
) -> PyResult<i64> {
    let default = match call.sampling {
        Some(config) => dimension(&attr(config, field)?, 1024)?,
        None => 1024,
    };
    let direct = dimension(&get(prompt, field)?, default)?;
    let settings = get(prompt, "mm_processor_kwargs")?;
    if mapping(&settings)? {
        dimension(&get(&settings, option)?, direct)
    } else {
        Ok(direct)
    }
}

fn images<'py>(media: &Bound<'py, PyAny>) -> PyResult<(bool, Bound<'py, PyAny>)> {
    let py = media.py();
    if mapping(media)? {
        for key in ["image", "img2img", "images"] {
            let value = get(media, key)?;
            if !value.is_none() {
                return Ok((
                    key != "images" || !value.is_instance_of::<PyList>() || !value.is_empty()?,
                    value,
                ));
            }
        }
    }
    Ok((false, py.None().into_bound(py)))
}

pub(in crate::policy) mod images;
pub(in crate::policy) mod record;

/// Called before AR input processing and before the request can queue.
/// Own the canonical image objects and the fields used by the handoff.
pub(in crate::policy) fn snapshot<'py>(
    original: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    if original.is_instance_of::<PyString>() {
        return Ok(original.clone());
    }
    let out = as_prompt(original.py(), Some(original))?.copy()?;
    for key in [
        "modalities",
        "mm_processor_kwargs",
        "additional_information",
    ] {
        if let Some(value) = out.get_item(key)? {
            if value.is_instance_of::<PyDict>() || value.is_instance_of::<PyList>() {
                out.set_item(key, value.call_method0("copy")?)?;
            }
        }
    }
    if let Some(source) = source_images(&out)? {
        let media = PyDict::new(original.py());
        media.set_item("image", source)?;
        out.set_item("multi_modal_data", media)?;
    }
    Ok(out.into_any())
}

/// Reuse the installed AR model's input boundary. GLM aliases img2img
/// to image. The vLLM base parser owns orientation, palette/alpha and
/// the distinction between image pixels and embeddings.
fn source_pixels<'py>(image: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    use pyo3::sync::PyOnceLock;
    static PARSER: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    static PROCESSOR: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    let py = image.py();
    let parser = PARSER.get_or_try_init(py, || {
        py.import("vllm.multimodal.parse")?
            .getattr("MultiModalDataParser")?
            .call0()
            .map(Bound::unbind)
    })?;
    let media = PyDict::new(py);
    media.set_item("image", image)?;
    let prepared = parser
        .bind(py)
        .call_method1("parse_mm_data", (media,))?
        .get_item("image")?
        .call_method0("get_processor_data")?;
    let rows = get(&prepared, "images")?;
    if rows.is_none() {
        return Err(bad(
            "native GLM requires pixels and does not support image embeddings",
        ));
    }
    let pil = py.import("PIL.Image")?;
    let class = pil.getattr("Image")?;
    let mut sources = Vec::new();
    for row in rows.try_iter()? {
        let row = row?;
        if row.is_instance(&class)? {
            if !row.getattr("mode")?.eq("RGB")? {
                return Err(bad("GLM parser did not return RGB image data"));
            }
            sources.push(row);
            continue;
        }
        // Diffusers expects float tensors/arrays in [0,1], whereas GLM's
        // AR processor consumes uint8 [0,255] and infers CHW/HWC itself.
        // Canonical RGB PIL is lossless on the diffusion wire. This
        // conversion never runs for ordinary PIL inputs.
        let dtype = row.getattr("dtype")?;
        if !dtype.eq(py.import("numpy")?.getattr("dtype")?.call1(("uint8",))?)?
            && !dtype.eq(py.import("torch")?.getattr("uint8")?)?
        {
            return Err(bad("native GLM requires uint8 image pixels"));
        }
        let processor = PROCESSOR.get_or_try_init(py, || {
            py.import("transformers.models.glm_image.image_processing_glm_image")?
                .getattr("GlmImageImageProcessor")?
                .call0()
                .map(Bound::unbind)
        })?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("do_convert_rgb", true)?;
        let rgb = processor
            .bind(py)
            .call_method("process_image", (row,), Some(&kwargs))?;
        let [channels, h, w] = rgb.getattr("shape")?.extract::<[usize; 3]>()?;
        if channels != 3
            || h == 0
            || w == 0
            || !rgb
                .getattr("dtype")?
                .eq(py.import("torch")?.getattr("uint8")?)?
        {
            return Err(bad("GLM processor returned an unsupported image layout"));
        }
        let array = rgb
            .call_method0("cpu")?
            .call_method1("permute", (1, 2, 0))?
            .call_method0("numpy")?;
        sources.push(pil.call_method1("fromarray", (array,))?);
    }
    if sources.is_empty() {
        return Err(bad("empty GLM source image list"));
    }
    if sources.len() == 1 && !image.is_instance_of::<PyList>() {
        return Ok(sources.remove(0));
    }
    Ok(PyList::new(py, sources)?.into_any())
}

fn source_images<'py>(original: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
    let prompt = as_prompt(original.py(), Some(original))?;
    let media = get(&prompt, "multi_modal_data")?;
    let (present, image) = images(&media)?;
    if mapping(&media)? {
        let mut names = 0;
        for key in ["image", "img2img", "images"] {
            if !get(&media, key)?.is_none() {
                names += 1;
            }
        }
        if names > 1 {
            return Err(bad("ambiguous GLM image aliases"));
        }
    }
    let modes = get(&prompt, "modalities")?;
    if !present && modes.is_instance_of::<PyList>() && modes.contains("img2img")? {
        return Err(bad("GLM image editing requires source images"));
    }
    if !present {
        return Ok(None);
    }
    source_pixels(&image).map(Some)
}

/// Verify the AR receipt before attaching any image to the installed
/// consumer. Standalone hooks still accept the ungrouped public payload.
pub(in crate::policy) fn attach_image(
    out: &Bound<'_, PyDict>,
    original: &Bound<'_, PyAny>,
    stream: &str,
) -> PyResult<()> {
    let source = source_images(original)?;
    let extra = get(out, "extra")?.cast_into::<PyDict>()?;
    let frames = get(&extra, "_prior_frames")?;
    let priors = get(&extra, "prior_token_image_ids")?;
    if source.is_none() && frames.is_none() && priors.is_none() {
        return Ok(());
    }
    let image = source.ok_or_else(|| bad("missing GLM source image"))?;
    if frames.is_none() || priors.is_none() || priors.len()? != 1 {
        return Err(bad("missing or ambiguous GLM source image or prior"));
    }
    let n = image.cast::<PyList>().map_or(1, |v| v.len());
    let packed = priors.get_item(0)?;
    let images::Manifest {
        grids,
        fingerprints,
        priors,
    } = images::check_frames(&frames, &packed, stream, n)?;
    extra.del_item("_prior_frames")?;
    extra.set_item("prior_token_image_ids", priors)?;
    extra.set_item(
        "source_image_fingerprints",
        images::pixels(&image, &grids, &fingerprints)?,
    )?;
    extra.set_item("prior_image_grids", grids)?;
    extra.set_item(
        "prior_image_fingerprints",
        fingerprints
            .iter()
            .map(|d| d.map(usize::from))
            .collect::<Vec<_>>(),
    )?;

    let media = PyDict::new(original.py());
    media.set_item("image", image)?;
    out.set_item("multi_modal_data", media)?;
    Ok(())
}

fn ids<'py>(
    torch: &Bound<'py, PyModule>,
    values: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let kw = PyDict::new(torch.py());
    kw.set_item("dtype", torch.getattr("long")?)?;
    torch.call_method("tensor", (values,), Some(&kw))
}

/// AR emits a preview and a 32-pixel target grid. For editing it may
/// omit the preview. Match the shared model grid_token_layout formula.
fn prior<'py>(
    torch: &Bound<'py, PyModule>,
    tokens: &Bound<'py, PyAny>,
    height: i64,
    width: i64,
    editing: bool,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let h = height / 32;
    let w = width / 32;
    if w > 0 && h == 0 {
        return Err(PyZeroDivisionError::new_err(
            "zero height in GLM image grid",
        ));
    }
    let ratio = if w > 0 { h as f64 / w as f64 } else { 1. };
    let small_h = ((ratio.sqrt() * 16.) as i64).max(1);
    let small_w = ((ratio.recip().sqrt() * 16.) as i64).max(1);
    let small = small_h * small_w;
    let values = ids(torch, tokens)?;
    let n = values.len()?;
    let end = if n > 0 && tokens.get_item(n - 1)?.eq(16385)? {
        n - 1
    } else {
        n
    };
    let Some(large) = h.checked_mul(w).filter(|n| *n <= end as i64) else {
        return Ok(None);
    };
    let complete = small <= end as i64 - large;
    if editing && complete {
        warning(torch.py(), &format!("GLM-Image detected a preview on an editing request. Skipping {small} preview tokens."))?;
    }
    if !editing && !complete {
        return Ok(None);
    }
    if !editing && (small_h, small_w) == (2 * h, 2 * w) {
        return Ok(Some(values.call_method1("narrow", (0, 0, small))?));
    }
    if h == 0 || w == 0 {
        return Err(bad("GLM image grid requires nonzero dimensions"));
    }
    let start = if complete { small } else { 0 };
    let target = values
        .call_method1("narrow", (0, start, large))?
        .call_method1("view", (h, w))?
        .call_method0("float")?;
    // Nearest-neighbor expansion from 32 pixels to DiT's 16-pixel grid.
    let upsampled = target
        .call_method1("repeat_interleave", (2, 0))?
        .call_method1("repeat_interleave", (2, 1))?
        .call_method0("long")?
        .call_method1("view", (-1,))?;
    Ok(Some(upsampled))
}

fn prior_images<'py>(
    torch: &Bound<'py, PyModule>,
    raw: &Bound<'py, PyAny>,
    fallback: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let py = torch.py();
    let tensor = torch.getattr("Tensor")?;
    if raw.is_instance(&tensor)? {
        return Ok(PyList::new(py, [raw])?.into_any());
    }
    if let Ok(rows) = raw.cast::<PyList>() {
        if fallback || (!rows.is_empty() && rows.get_item(0)?.is_instance(&tensor)?) {
            return Ok(raw.clone());
        }
        if !rows.is_empty() && rows.get_item(0)?.is_instance_of::<PyList>() {
            let tensors = PyList::empty(py);
            for item in rows.iter() {
                tensors.append(ids(torch, &item)?)?;
            }
            return Ok(tensors.into_any());
        }
    }
    Ok(py.None().into_bound(py))
}

pub(super) fn build<'py>(call: Call<'_, 'py>) -> PyResult<Payload<'py>> {
    if !call.sources.is_truthy()? {
        return Ok(None);
    }
    let py = call.sources.py();
    let torch = py.import("torch")?;
    let source = call.sources.get_item(0)?;
    let output = source.getattr("outputs")?.get_item(0)?;
    let tokens = output.getattr("cumulative_token_ids")?;
    let prompt = as_prompt(py, call.prompt)?;
    let text = match at(call.prompt, 0)? {
        Some(v) if v.is_instance_of::<PyString>() => v,
        _ => caption(&prompt)?,
    };
    let height = size(call, &prompt, "height", "target_h")?;
    let width = size(call, &prompt, "width", "target_w")?;
    let media = get(&prompt, "multi_modal_data")?;
    let (present, image) = images(&media)?;
    let modes = get(&prompt, "modalities")?;
    let mut mm = attr(&source, "multimodal_output")?;
    let fallback = !mm.is_truthy()?;
    if fallback {
        mm = attr(&output, "multimodal_output")?;
    }
    let raw = if mm.is_truthy()? && mapping(&mm)? {
        get(&get(&mm, "ids")?, "prior_image")?
    } else {
        py.None().into_bound(py)
    };
    let editing = present
        || (!fallback && !raw.is_none())
        || (modes.is_instance_of::<PyList>() && modes.contains("img2img")?);
    let skip = || -> PyResult<Payload<'py>> {
        let mode = if editing { "i2i" } else { "t2i" };
        warning(py,&format!("GLM-Image token parse failed for target={height}x{width} mode={mode} raw_tokens={}",tokens.len()?))?;
        Ok(None)
    };
    let prior = match prior(&torch, &tokens, height, width, editing) {
        Ok(Some(v)) => v,
        Ok(None) => return skip(),
        Err(e) if e.is_instance_of::<PyValueError>(py) => return skip(),
        Err(e) => return Err(e),
    };
    let extra = PyDict::new(py);
    extra.set_item("prior_token_ids", prior)?;
    if mm.is_truthy()? && mapping(&mm)? {
        let frames = get(&get(&mm, "ids")?, "prior_frames")?;
        if !frames.is_none() {
            extra.set_item("_prior_frames", frames)?;
        }
    }
    extra.set_item(
        "prior_token_image_ids",
        prior_images(&torch, &raw, fallback)?,
    )?;
    let out = PyDict::new(py);
    out.set_item("prompt", text)?;
    out.set_item("height", height)?;
    out.set_item("width", width)?;
    out.set_item("extra", extra)?;
    if call.multimodal && media.is_truthy()? {
        let first = if let Ok(rows) = image.cast::<PyList>() {
            if rows.is_empty() {
                py.None().into_bound(py)
            } else {
                rows.get_item(0)?
            }
        } else {
            image
        };
        out.set_item("pil_image", first)?;
    }
    forward_options(&prompt, &out)?;
    Ok(Some(out))
}
