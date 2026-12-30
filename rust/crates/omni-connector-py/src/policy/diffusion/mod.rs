// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Engine prompts for synchronous diffusion pipelines. Only the H3 encoder
//! publishes a worker-built payload. Wan publishes on the diffusion runner.
mod h3;
pub(super) mod inputs;

use super::*;
use pyo3::exceptions::{PyRuntimeError, PyTypeError};
use pyo3::types::{PyString, PyTuple};

fn bad(message: impl Into<String>) -> PyErr {
    PyRuntimeError::new_err(message.into())
}

struct Encoder;

/// Public run() inputs bypass the model runner. Require a complete
/// conditioning payload before granting the resumed request a worker row.
pub(crate) fn validate_worker_frame(frame: &Bound<'_, PyDict>) -> PyResult<()> {
    if frame.len() != 2 || !frame.contains("meta")? {
        return Err(bad("unexpected external diffusion worker payload"));
    }
    let value = frame
        .get_item("encoder_output")?
        .ok_or_else(|| bad("external diffusion worker payload has no encoder output"))?;
    h3::normalize(&value)?;
    Ok(())
}

pub(super) fn builder(_: &str, _: Config<'_, '_>) -> PyResult<Box<dyn StagePolicy>> {
    Ok(Box::new(Encoder))
}

impl StagePolicy for Encoder {
    fn build<'py>(&mut self, step: Step<'_, 'py>) -> PyResult<Payload<'py>> {
        if step.output.is_none() {
            return Ok(None);
        }
        let payload = PyDict::new(step.output.py());
        payload.set_item("encoder_output", h3::normalize(step.output)?)?;
        Ok(Some(payload))
    }

    fn allows_segments(&self) -> bool {
        false
    }
}

enum Handoff {
    Wan,
    Encoder,
    Decoder,
}

pub(super) fn wan() -> Box<dyn InputTransform> {
    Box::new(Handoff::Wan)
}
pub(super) fn encoder() -> Box<dyn InputTransform> {
    Box::new(Handoff::Encoder)
}
pub(super) fn decoder() -> Box<dyn InputTransform> {
    Box::new(Handoff::Decoder)
}

impl InputTransform for Handoff {
    fn single_result(&self) -> bool {
        !matches!(self, Self::Wan)
    }

    fn transform<'py>(
        &mut self,
        sources: &Bound<'py, PyAny>,
        prompt: Option<&Bound<'py, PyAny>>,
        streaming: bool,
        _new_prompt_len: Option<usize>,
    ) -> PyResult<Bound<'py, PyList>> {
        if streaming {
            return Err(PyValueError::new_err(
                "diffusion handoff requires a completed input",
            ));
        }
        let py = sources.py();
        let out = PyList::empty(py);
        if matches!(self, Self::Wan) {
            for (idx, source) in sources.try_iter()?.enumerate() {
                out.append(wan_prompt(&source?, at(prompt, idx)?)?)?;
            }
            return Ok(out);
        }
        let count = sources.len()?;
        if count == 0 {
            return Ok(out);
        }
        let encoder = matches!(self, Self::Encoder);
        if count != 1 {
            let role = if encoder {
                "DiT requires exactly one encoder source"
            } else {
                "decoder requires exactly one DiT source"
            };
            return Err(bad(format!("MiniMax H3 {role}, got {count}")));
        }
        let source = sources.get_item(0)?;
        if (!encoder || source.hasattr("finished")?) && !source.getattr("finished")?.is_truthy()? {
            return Ok(out);
        }
        let target = h3_prompt(py, prompt)?;
        let original = ops::get(&target, "additional_information")?;
        let mut id = ops::get(&original, "global_request_id")?;
        if id.is_instance_of::<PyList>() || id.is_instance_of::<PyTuple>() {
            id = if id.is_empty()? {
                py.None().into_bound(py)
            } else {
                id.get_item(0)?
            };
        }
        let expected = (!id.is_none()).then(|| id.str()).transpose()?;
        if encoder {
            let source_id = attr(&source, "request_id")?;
            if let Some(id) = expected {
                if !source_id.is_none() && !source_id.str()?.as_any().eq(&id)? {
                    return Err(bad(
                        "MiniMax H3 encoder request ID does not match the diffusion request",
                    ));
                }
            }
            to_dit(&source, &target, original)?;
        } else {
            if let Some(id) = &expected {
                if !source.getattr("request_id")?.eq(id)? {
                    return Err(bad(
                        "MiniMax H3 DiT request ID does not match the decoder request",
                    ));
                }
            }
            to_decoder(&source, &target, expected)?;
        }
        remove(&target, "model_intermediate_buffer")?;
        out.append(target)?;
        Ok(out)
    }
}

fn at<'py>(prompt: Option<&Bound<'py, PyAny>>, i: usize) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Some(p) = prompt else { return Ok(None) };
    if let Ok(items) = p.cast::<PyList>() {
        return (i < items.len()).then(|| items.get_item(i)).transpose();
    }
    Ok((i == 0).then(|| p.clone()))
}

fn remove(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<()> {
    if dict.contains(key)? {
        dict.del_item(key)?;
    }
    Ok(())
}

fn h3_prompt<'py>(
    py: Python<'py>,
    prompt: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    if let Some(p) = at(prompt, 0)? {
        if let Ok(dict) = p.cast::<PyDict>() {
            return dict.copy();
        }
        if p.is_instance_of::<PyString>() {
            result.set_item("prompt", p)?;
            return Ok(result);
        }
    } else if prompt.is_some() {
        return Ok(result);
    }
    Err(PyTypeError::new_err("invalid MiniMax H3 prompt type"))
}

fn copy_group<'py>(v: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    if v.is_none() {
        return Ok(PyDict::new(v.py()));
    }
    if let Ok(d) = v.cast::<PyDict>() {
        return d.copy();
    }
    Ok(v.py()
        .get_type::<PyDict>()
        .call1((v,))?
        .cast_into::<PyDict>()?)
}

fn to_dit<'py>(
    source: &Bound<'py, PyAny>,
    out: &Bound<'py, PyDict>,
    original: Bound<'py, PyAny>,
) -> PyResult<()> {
    let completions = attr(source, "outputs")?;
    let count = completions.cast::<PyList>().map_or(0, |v| v.len());
    if count != 1 {
        return Err(bad(format!(
            "MiniMax H3 encoder must return exactly one completion, got {count}"
        )));
    }
    let payload = attr(&completions.get_item(0)?, "multimodal_output")?;
    let info = copy_group(original)?;
    for (section, field) in [
        ("hidden_states", "layers"),
        ("meta", "minimax_h3_encoder_request"),
    ] {
        let group = copy_group(ops::get(&info, section)?)?;
        remove(&group, field)?;
        if group.is_empty() {
            remove(&info, section)?;
        } else {
            info.set_item(section, group)?;
        }
    }
    // Only the current encoder can supply conditioning. An omitted
    // completion delegates to the implicit stage key on the DiT worker.
    remove(out, "encoder_output")?;
    remove(&info, "encoder_output")?;
    if !payload.is_none() {
        info.set_item("encoder_output", h3::normalize(&payload)?)?;
    }
    out.set_item("additional_information", info)?;
    let media = ops::get(out, "multi_modal_data")?;
    let kept = PyDict::new(source.py());
    for name in [
        "source_video",
        "source_audio",
        "video_noise_mask",
        "audio_noise_mask",
    ] {
        let v = ops::get(&media, name)?;
        if !v.is_none() {
            kept.set_item(name, v)?;
        }
    }
    out.set_item("multi_modal_data", (!kept.is_empty()).then_some(kept))
}

fn to_decoder<'py>(
    source: &Bound<'py, PyAny>,
    out: &Bound<'py, PyDict>,
    expected: Option<Bound<'py, PyString>>,
) -> PyResult<()> {
    let py = source.py();
    let latents = source.getattr("latents")?;
    let meta = ops::get(&source.getattr("multimodal_output")?, "metadata")?;
    let options = ops::get(&meta, "minimax_h3_decode")?;
    let mapping = py.import("collections.abc")?.getattr("Mapping")?;
    if !latents.is_instance(&mapping)? || !options.is_instance(&mapping)? {
        return Err(bad("MiniMax H3 DiT returned no decoder latent payload"));
    }
    let payload = copy_group(options)?;
    payload.set_item("video_latents", latents.get_item("video")?)?;
    payload.set_item("audio_latents", latents.get_item("audio")?)?;
    let info = PyDict::new(py);
    info.set_item("minimax_h3_decode", payload)?;
    if let Some(id) = expected {
        info.set_item("global_request_id", id)?;
    }
    out.set_item("additional_information", info)?;
    out.set_item("multi_modal_data", py.None())
}

fn wan_prompt<'py>(
    source: &Bound<'py, PyAny>,
    original: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(source.py());
    if let Some(p) = original {
        let prompt = if p.is_instance_of::<PyDict>() {
            p
        } else if p.hasattr("_asdict")? {
            p.call_method0("_asdict")?
        } else {
            attr(&p, "__dict__")?
        };
        for key in [
            "prompt",
            "negative_prompt",
            "height",
            "width",
            "num_frames",
            "num_inference_steps",
            "guidance_scale",
            "guidance_scale_2",
            "boundary_ratio",
            "fps",
            "seed",
            "modalities",
            "output_type",
            "num_outputs_per_prompt",
            "max_sequence_length",
        ] {
            let value = ops::get(&prompt, key)?;
            if !value.is_none() {
                out.set_item(key, value)?;
            }
        }
    }
    for name in ["_custom_output", "custom_output"] {
        let data = attr(source, name)?;
        let Ok(values) = data.cast::<PyDict>() else {
            continue;
        };
        if values.is_empty() {
            continue;
        }
        for (key, value) in values.iter() {
            if value.is_none() {
                continue;
            }
            let name = key.extract::<String>()?;
            if !name.starts_with('_') || name.ends_with("_transfer") {
                out.set_item(key, value)?;
            }
        }
        break;
    }
    Ok(out)
}
