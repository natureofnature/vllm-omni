// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Reference audio and conditioning for Fish Speech and Drama.

use super::*;

/// Explicit null suppresses the alias. Only a missing key falls back.
fn selected<'py>(info: &Bound<'py, PyDict>, key: &str, alias: &str) -> PyResult<Bound<'py, PyAny>> {
    scalar(match info.get_item(key)? {
        Some(value) => value,
        None => get(info, alias)?,
    })
}

fn reference<'py>(info: &Bound<'py, PyDict>) -> PyResult<Option<(Bound<'py, PyAny>, i64)>> {
    let mut wav = selected(info, "ref_audio_wav", "tts_ref_audio_wav")?;
    let mut sr = selected(info, "ref_audio_sr", "tts_ref_audio_sr")?;
    if wav.is_none() {
        let pair = selected(info, "ref_audio", "tts_ref_audio")?;
        if (pair.is_instance_of::<PyList>() || pair.is_instance_of::<PyTuple>()) && pair.len()? == 2
        {
            wav = pair.get_item(0)?;
            sr = pair.get_item(1)?;
        }
    }
    if wav.is_none() || sr.is_none() {
        return Ok(None);
    }
    let rate = as_int(&sr)?.extract::<i64>()?;
    if rate <= 0 {
        return Ok(None);
    }
    let py = info.py();
    let torch = py.import("torch")?;
    let audio = if wav.is_instance(&torch.getattr("Tensor")?)? {
        wav.call_method0("detach")?
            .call_method1("to", (torch.getattr("float32")?,))?
            .call_method1("reshape", (-1,))?
    } else {
        let np = py.import("numpy")?;
        let flat = np
            .call_method1("asarray", (wav, np.getattr("float32")?))?
            .call_method1("reshape", (-1,))?;
        torch.call_method1("from_numpy", (flat,))?
    };
    if audio.call_method0("numel")?.extract::<usize>()? == 0 {
        return Ok(None);
    }
    // The model may still be using a buffer after the source is released.
    Ok(Some((audio.call_method0("clone")?, rate)))
}

fn valid(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(value.cast::<PyString>().is_ok() && !router::strip(value.extract::<&str>()?).is_empty())
}

fn voice_fields(info: &Bound<'_, PyDict>, out: &Bound<'_, PyDict>) -> PyResult<()> {
    for key in ["voice_name", "voice_created_at"] {
        let value = scalar(get(info, key)?)?;
        if !value.is_none() {
            out.set_item(key, value)?;
        }
    }
    Ok(())
}

pub(super) fn s2<'py>(
    info: &Bound<'py, PyDict>,
    text: &str,
    close: bool,
    tools: &Tools,
) -> PyResult<Bound<'py, PyDict>> {
    let py = info.py();
    let fish = py.import("vllm_omni.model_executor.models.fish_speech.prompt_utils")?;
    let tokenizer = tools.tokenizer.bind(py);
    let out = PyDict::new(py);
    let mut text_limit = None;
    if !close {
        let limit = scalar(get(info, "tts_max_new_tokens")?)?;
        let audio = reference(info)?;
        let transcript = selected(info, "ref_text", "tts_ref_text")?;
        if let Some((wav, sr)) = audio {
            if valid(&transcript)? {
                let normalized =
                    fish.call_method1("normalize_fish_voice_clone_texts", (text, transcript))?;
                let spoken = normalized.get_item(0)?;
                let reference = normalized.get_item(1)?;
                let dac = py.import("vllm_omni.model_executor.models.fish_speech.dac_utils")?;
                let rate = dac.getattr("DAC_SAMPLE_RATE")?.extract::<f64>()?;
                let hop = dac.getattr("DAC_HOP_LENGTH")?.extract::<f64>()?;
                let samples = wav.call_method0("numel")?.extract::<f64>()?;
                let resampled = (samples * rate / sr as f64).ceil().max(1.);
                let semantic = (resampled / hop).ceil().max(1.) as usize;
                let size = fish.call_method1(
                    "estimate_fish_voice_clone_prompt_len_from_normalized",
                    (tokenizer, &spoken, &reference, semantic),
                )?;
                out.set_item("text", spoken)?;
                out.set_item("ref_text", reference)?;
                out.set_item("ref_audio_wav", wav)?;
                out.set_item("ref_audio_sr", sr)?;
                out.set_item("fish_structured_voice_clone", true)?;
                voice_fields(info, &out)?;
                if !limit.is_none() {
                    out.set_item("max_new_tokens", as_int(&limit)?)?;
                }
                return placeholders(1, &size, &out);
            }
        }
        if !limit.is_none() {
            text_limit = Some(limit);
        }
    }
    let encoded = fish.call_method1("build_fish_text_only_prompt_ids", (tokenizer, text))?;
    out.set_item("text", PyList::new(py, [encoded.get_item(1)?])?)?;
    if close {
        out.set_item("max_new_tokens", vec![1])?;
        out.set_item("fish_tts_close_only", vec![true])?;
    } else if let Some(limit) = text_limit {
        out.set_item("max_new_tokens", PyList::new(py, [as_int(&limit)?])?)?;
    }
    prompt(&encoded.get_item(0)?, &out)
}

pub(super) fn drama<'py>(
    info: &Bound<'py, PyDict>,
    text: &str,
    close: bool,
    tools: &Tools,
) -> PyResult<Bound<'py, PyDict>> {
    let py = info.py();
    let out = PyDict::new(py);
    out.set_item("text", text)?;
    if close {
        out.set_item("max_new_tokens", 1)?;
        out.set_item("fish_tts_close_only", true)?;
    }
    let codes = selected(info, "ref_codes", "ref_audio_codes")?;
    let transcript = selected(info, "ref_text", "tts_ref_text")?;
    if !codes.is_none() {
        let torch = py.import("torch")?;
        let reference = if codes.is_instance(&torch.getattr("Tensor")?)? {
            codes.call_method0("detach")?.call_method0("clone")?
        } else {
            let kw = PyDict::new(py);
            kw.set_item("dtype", torch.getattr("long")?)?;
            torch.call_method("tensor", (codes,), Some(&kw))?
        };
        out.set_item("ref_codes", reference)?;
        if valid(&transcript)? {
            out.set_item("ref_text", transcript)?;
        }
    } else if let Some((wav, sr)) = reference(info)? {
        if valid(&transcript)? {
            out.set_item("ref_text", transcript)?;
            out.set_item("ref_audio_wav", wav)?;
            out.set_item("ref_audio_sr", sr)?;
        }
    }
    voice_fields(info, &out)?;
    let kw = PyDict::new(py);
    kw.set_item("tokenizer", tools.tokenizer.bind(py))?;
    let size = py
        .import("vllm_omni.model_executor.models.fish_omni.fish_omni_model")?
        .getattr("FishOmniForConditionalGeneration")?
        .call_method(
            "estimate_prompt_len_from_additional_information",
            (&out,),
            Some(&kw),
        )?;
    placeholders(1, &size, &out)
}
