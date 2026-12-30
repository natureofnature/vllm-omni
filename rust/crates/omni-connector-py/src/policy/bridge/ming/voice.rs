// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Select the synthesis prompt and exactly one speaker identity. The
//! canonical voice names and instruction templates come from the model.

use super::*;
use pyo3::exceptions::PyValueError;

const VOICES: &str = "vllm_omni.model_executor.models.ming_flash_omni.omni_voice";
const CAPTIONS: &str = "vllm_omni.model_executor.models.ming_flash_omni.prompt_utils";
const REFERENCE: &str = "vllm_omni.model_executor.models.ming_flash_omni.reference_audio";
const CONTROLS: &[&str] = &[
    "prompt_audio_mode",
    "speaker_conditioning",
    "cfg",
    "cfg_strength",
    "sigma",
    "temperature",
    "max_steps",
    "max_decode_steps",
    "min_decode_steps",
    "stop_threshold",
    "use_zero_spk_emb",
    "use_static_cache",
    "normalize_text",
    "scrub_markup",
    "tn_mode",
    "duration_limit",
    "stream_decode",
    "trim_trailing_silence",
    "seed",
];

fn language(text: &str) -> &'static str {
    if text.chars().any(
        |ch| matches!(ch as u32,0x3400..=0x4dbf|0x4e00..=0x9fff|0xf900..=0xfaff|0x20000..=0x323af),
    ) {
        "Chinese"
    } else {
        "English"
    }
}

fn speaker<'py>(value: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let Ok(list) = value.cast::<PyList>() else {
        return Ok(value);
    };
    if list.is_empty() || list.get_item(0)?.hasattr("device")? {
        return Ok(value);
    }
    // One independently addressed [1, 192] tensor per speaker.
    let py = value.py();
    let torch = py.import("torch")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", torch.getattr("float32")?)?;
    let vectors = torch
        .getattr("as_tensor")?
        .call((list,), Some(&kwargs))?
        .call_method1("reshape", (-1, 192))?;
    let speakers = PyList::empty(py);
    for vector in vectors.try_iter()? {
        speakers.append(vector?.call_method1("unsqueeze", (0,))?)?;
    }
    Ok(speakers.into_any())
}

fn resolve<'py>(
    info: &Bound<'py, PyDict>,
    controls: &Bound<'py, PyAny>,
    fields: &[String],
    counts: Option<&mut Metrics>,
) -> PyResult<()> {
    let py = info.py();
    let mode = get(controls, "voice_mode")?;
    if (!mode.is_none() && !mode.eq("reference")?) || !get(controls, "ip_name")?.is_none() {
        return Err(PyValueError::new_err(
            r#"Use audio.output.voice: {"id": "voice name"}; voice_mode only supports reference"#,
        ));
    }
    let voices = py.import(VOICES)?;
    let selected = get(controls, "voice_name")?;
    let mut name = if let Ok(text) = selected.cast::<PyString>() {
        let key = text.call_method0("strip")?.call_method0("lower")?;
        voices.getattr("_IP_VOICES")?.call_method1("get", (key,))?
    } else {
        py.None().into_bound(py)
    };
    let packed = fields
        .first()
        .ok_or_else(|| PyValueError::new_err("missing packed Ming reference fields"))?;
    let reference = get(controls, "prompt_wav")?.is_truthy()?
        || !get(controls, packed)?.is_none()
        || get(controls, "reference_audio")?.is_truthy()?
        || selected.is_truthy()?
        || !get(controls, "spk_emb")?.is_none();
    if name.is_none() && !reference && mode.is_none() {
        name = voices.getattr("DEFAULT_IP_VOICE")?;
    }
    if !name.is_none() {
        let identity = PyDict::new(py);
        identity.set_item("IP", &name)?;
        info.set_item("voice_mode", "ip")?;
        info.set_item("ip_name", name)?;
        let caption = || {
            py.import(CAPTIONS)?
                .getattr("create_instruction")?
                .call1((identity,))
        };
        let value = match counts {
            Some(metrics) => metrics.measure(Tool::Caption, caption)?,
            None => caption()?,
        };
        info.set_item("instruction", value)?;
        info.set_item("speaker_conditioning", "mute")?;
        info.set_item("prompt_audio_mode", "none")?;
        info.set_item("use_zero_spk_emb", false)?;
        for key in [
            "prompt_wav",
            "reference_audio",
            "prompt_text",
            "spk_emb",
            "prompt_wav_lat",
            "prompt_wav_emb",
            "voice_name",
        ]
        .into_iter()
        .chain(fields.iter().map(String::as_str))
        {
            info.set_item(key, py.None())?;
        }
        return Ok(());
    }
    if !reference {
        return Err(PyValueError::new_err(
            "reference voice_mode requires reference audio, a stored voice, or a speaker embedding",
        ));
    }
    let audio = get(controls, "prompt_audio_mode")?;
    let audio = if audio.is_truthy()? {
        if !audio.eq("continuation")? && !audio.eq("speaker_only")? {
            return Err(PyValueError::new_err(
                "reference voice_mode requires continuation or speaker_only prompt_audio_mode",
            ));
        }
        audio
    } else {
        let continuation = get(controls, "prompt_text")?.is_truthy()? || selected.is_truthy()?;
        PyString::new(
            py,
            if continuation {
                "continuation"
            } else {
                "speaker_only"
            },
        )
        .into_any()
    };
    for key in ["prompt_wav", "reference_audio", "prompt_text", "voice_name"]
        .into_iter()
        .chain(fields.iter().map(String::as_str))
    {
        info.set_item(key, get(controls, key)?)?;
    }
    info.set_item("voice_mode", "reference")?;
    info.set_item("ip_name", py.None())?;
    info.set_item("instruction", py.None())?;
    info.set_item("speaker_conditioning", "prompt")?;
    info.set_item("prompt_audio_mode", audio)?;
    info.set_item("use_zero_spk_emb", false)?;
    Ok(())
}

pub(super) fn condition<'py>(
    text: &str,
    controls: &Bound<'py, PyAny>,
    counts: Option<&mut Metrics>,
) -> PyResult<Bound<'py, PyDict>> {
    let py = controls.py();
    let info = PyDict::new(py);
    info.set_item("ming_task", "omni")?;
    info.set_item("text", text)?;
    info.set_item("spk_emb", speaker(get(controls, "spk_emb")?)?)?;
    for key in [
        "voice_name",
        "prompt_text",
        "prompt_wav_lat",
        "prompt_wav_emb",
    ] {
        info.set_item(key, get(controls, key)?)?;
    }
    info.set_item(
        "max_text_length",
        controls.call_method1("get", ("max_text_length", 50))?,
    )?;
    let fields = py
        .import(REFERENCE)?
        .getattr("REFERENCE_AUDIO_FIELDS")?
        .extract::<Vec<String>>()?;
    for key in ["prompt", "instruction", "prompt_wav", "reference_audio"]
        .into_iter()
        .chain(fields.iter().map(String::as_str))
        .chain(CONTROLS.iter().copied())
    {
        if controls.contains(key)? {
            info.set_item(key, controls.get_item(key)?)?;
        }
    }
    if !get(&info, "prompt")?.is_truthy()? {
        let template = py.import(CAPTIONS)?.getattr("DEFAULT_PROMPT")?;
        let language = language(text);
        info.set_item(
            "prompt",
            format!(
                "{}Target language: {language}.\n",
                template.extract::<&str>()?
            ),
        )?;
    }
    resolve(&info, controls, &fields, counts)?;
    Ok(info)
}
