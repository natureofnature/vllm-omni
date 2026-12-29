// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Per-processor Qwen tokenizer and model-dependent prompt sizing.
// The model owns BPE and layout. AURA additionally supports precomputed
//! IDs and a text estimate when an optional tokenizer is unavailable.

use super::super::models::{self, as_int, Tools};
use super::*;
use pyo3::exceptions::PyException;
use pyo3::types::{PyBool, PyFloat, PyInt};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

const HUB: &str = "models--Qwen--Qwen3-TTS-12Hz-1.7B-CustomVoice";

fn model_path(info: &Bound<'_, PyDict>) -> PyResult<String> {
    for key in ["tts_tokenizer", "tts_model", "qwen3_tts_model"] {
        if let Some(value) = first(info, key)? {
            if let Ok(path) = value.cast::<PyString>() {
                let path = text::strip(path.to_str()?);
                if !path.is_empty() {
                    return Ok(path.to_owned());
                }
            }
        }
    }
    for key in ["VLLM_AURA_TTS_TOKENIZER", "VLLM_AURA_TTS_MODEL"] {
        if let Ok(value) = std::env::var(key) {
            let path = text::strip(&value);
            if !path.is_empty() {
                return Ok(path.to_owned());
            }
        }
    }
    let py = info.py();
    let home: PathBuf = py
        .import("pathlib")?
        .getattr("Path")?
        .call_method0("home")?
        .extract()?;
    for root in [
        PathBuf::from("/workspace/models/Qwen3-TTS-12Hz-1.7B-CustomVoice"),
        PathBuf::from("/workspace/models/hub")
            .join(HUB)
            .join("snapshots/0c0e3051f131929182e2c023b9537f8b1c68adfe"),
        home.join(".cache/huggingface/hub").join(HUB),
    ] {
        if root.join("tokenizer_config.json").is_file() {
            return Ok(root.to_string_lossy().into_owned());
        }
        let dir = root.join("snapshots");
        if dir.is_dir() {
            let mut paths = std::fs::read_dir(dir)?
                .map(|r| r.map(|d| d.path()))
                .collect::<Result<Vec<_>, _>>()?;
            paths.sort();
            if let Some(path) = paths
                .iter()
                .find(|p| p.join("tokenizer_config.json").is_file())
            {
                return Ok(path.to_string_lossy().into_owned());
            }
        }
    }
    py.import(SETTINGS)?
        .getattr("DEFAULT_QWEN3_TTS_TOKENIZER")?
        .extract()
}

fn warning(py: Python<'_>, message: &str) -> PyResult<()> {
    py.import(SETTINGS)?
        .getattr("logger")?
        .call_method1("warning", (message,))?;
    Ok(())
}

fn load(py: Python<'_>, path: &str) -> PyResult<Tools> {
    let lib = py.import("transformers")?;
    let opts = PyDict::new(py);
    opts.set_item("trust_remote_code", true)?;
    opts.set_item("padding_side", "left")?;
    let tokenizer =
        lib.getattr("AutoTokenizer")?
            .call_method("from_pretrained", (path,), Some(&opts))?;
    opts.del_item("padding_side")?;
    let configured = || {
        let cfg =
            lib.getattr("AutoConfig")?
                .call_method("from_pretrained", (path,), Some(&opts))?;
        let talker = attr(&cfg, "talker_config")?;
        let cfg = if talker.is_truthy()? { talker } else { cfg };
        Tools::tables(tokenizer.clone(), &cfg, false, &py.get_type::<PyDict>())
    };
    match configured() {
        Ok(tools) => Ok(tools),
        Err(err) if err.is_instance_of::<PyException>(py) => {
            let file = Path::new(path).join("config.json");
            if !file.is_file() {
                warning(py, "Qwen3-TTS talker_config unavailable for prompt_len")?;
                return Ok(Tools::new(tokenizer));
            }
            let raw = py
                .import("json")?
                .call_method1("loads", (std::fs::read_to_string(file)?,))?;
            let talker = get(raw.cast::<PyDict>()?, "talker_config")?;
            let cfg = if talker.is_instance_of::<PyDict>() {
                talker
            } else {
                raw
            };
            Tools::tables(tokenizer, &cfg, true, &py.get_type::<PyDict>())
        }
        Err(err) => Err(err),
    }
}

#[derive(Default)]
pub(super) struct Cache(Mutex<Option<(String, Arc<Tools>)>>);

impl Cache {
    fn resolve(&self, py: Python<'_>, path: String) -> PyResult<Arc<Tools>> {
        if let Some((_, tools)) = self
            .0
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
            .filter(|(name, _)| *name == path)
        {
            return Ok(Arc::clone(tools));
        }
        let tools = Arc::new(load(py, &path)?);
        let old = self
            .0
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .replace((path, Arc::clone(&tools)));
        drop(old);
        Ok(tools)
    }

    pub(super) fn official(
        &self,
        source: &Bound<'_, PyDict>,
        out: &Bound<'_, PyDict>,
        task: &str,
    ) -> PyResult<Option<i64>> {
        let py = source.py();
        let path = model_path(source)?;
        let result = self
            .resolve(py, path)
            .and_then(|tools| as_int(&models::length(out, task, &tools)?)?.extract());
        match result {
            Ok(size) => Ok(Some(size)),
            Err(err) if err.is_instance_of::<PyException>(py) => {
                warning(
                    py,
                    "Qwen3-TTS prompt length unavailable, falling back to the AURA estimate",
                )?;
                Ok(None)
            }
            Err(err) => Err(err),
        }
    }
}

fn samples(count: f64, rate: f64) -> Option<i64> {
    (count > 0.0 && rate > 0.0).then(|| ((count / rate * 12.5).ceil() as i64).max(1))
}

pub(super) fn reference(audio: &Bound<'_, PyAny>) -> PyResult<Option<i64>> {
    let py = audio.py();
    let mut item = audio.clone();
    let mut seen = std::collections::HashSet::new();
    while let Ok(wrapper) = item.cast::<PyList>() {
        if wrapper.is_empty() {
            return Ok(None);
        }
        if !seen.insert(wrapper.as_ptr()) {
            return Err(PyValueError::new_err("recursive tts_ref_audio list"));
        }
        item = wrapper.get_item(0)?;
    }
    if let Ok(parts) = item.cast::<PyTuple>() {
        if parts.len() != 2 {
            return Ok(None);
        }
        let rate = parts.get_item(1)?;
        if !rate.is_instance_of::<PyInt>() && !rate.is_instance_of::<PyFloat>() {
            return Ok(None);
        }
        let rate = as_int(&rate)?.extract::<f64>()?;
        if rate <= 0.0 {
            return Ok(None);
        }
        let wav = parts.get_item(0)?;
        if wav.hasattr("__len__")? {
            return Ok(samples(wav.len()? as f64, rate));
        }
        let shape = attr(&wav, "shape")?;
        if shape.is_truthy()? {
            return Ok(samples(shape.get_item(-1)?.extract()?, rate));
        }
    }
    if let Ok(path) = item.cast::<PyString>() {
        let path = path.to_str()?;
        if path.to_lowercase().ends_with(".wav") && Path::new(path).is_file() {
            let probe = || -> PyResult<Option<i64>> {
                let meta = py.import("soundfile")?.call_method1("info", (path,))?;
                let count = as_int(&meta.getattr("frames")?)?.extract::<f64>()?;
                let rate = as_int(&meta.getattr("samplerate")?)?.extract::<f64>()?;
                Ok(samples(count, rate))
            };
            return match probe() {
                Err(error) if error.is_instance_of::<PyException>(py) => Ok(None),
                result => result,
            };
        }
    }
    Ok(None)
}

// A contiguous non-CJK run (spaces included) is approximately one
// token per four Unicode scalar values. CJK punctuation counts singly.
fn count(text: &str) -> i64 {
    let (mut total, mut run) = (0, 0);
    for c in text.chars() {
        match c as u32 {
            0x4e00..=0x9fff | 0x3400..=0x4dbf | 0x3000..=0x303f | 0xff00..=0xffef => {
                total += 1 + (run + 3) / 4;
                run = 0;
            }
            _ => run += 1,
        }
    }
    total + (run + 3) / 4
}

pub(super) fn fallback(
    source: &Bound<'_, PyDict>,
    out: &Bound<'_, PyDict>,
    task: &str,
    text: &str,
    ids: Option<usize>,
) -> PyResult<i64> {
    let language = get(out, "language")?.get_item(0)?.str()?;
    let instruct = get(out, "instruct")?.get_item(0)?.str()?;
    let body = text::strip(instruct.to_str()?);
    let instruction = if body.is_empty() { 0 } else { 5 + count(body) };
    let assistant = ids.map_or_else(|| 8 + count(text), |len| len as i64);
    let prefill = if text::strip(language.to_str()?).to_lowercase() == "auto" {
        3
    } else {
        4
    };
    let speaker = i64::from(matches!(task, "Base" | "CustomVoice"));
    let base = instruction + 3 + prefill + speaker + 1;
    let non_stream = match first(source, "tts_non_streaming_mode")? {
        Some(value) if value.is_instance_of::<PyBool>() => value.is_truthy()?,
        _ => matches!(task, "CustomVoice" | "VoiceDesign"),
    };
    if task == "Base" && !flag(out, "x_vector_only_mode")? {
        if let Some(value) = first(out, "ref_code_length")? {
            let reference = value.extract::<i64>()?;
            let extra = if non_stream {
                (assistant - 8).max(0) + 1
            } else {
                0
            };
            return reference.checked_add(base + 1 + extra).ok_or_else(|| {
                pyo3::exceptions::PyOverflowError::new_err("AURA reference length too large")
            });
        }
    }
    Ok(base
        + match task {
            "Base" | "CustomVoice" | "VoiceDesign" if non_stream => (assistant - 6).max(0),
            "Base" | "CustomVoice" | "VoiceDesign" => 1,
            _ => assistant.max(1),
        })
}
