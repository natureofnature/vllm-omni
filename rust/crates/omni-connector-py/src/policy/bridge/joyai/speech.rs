// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use super::*;
use pyo3::types::PyCFunction;

const MODEL: &str = "vllm_omni.model_executor.models.joyai_vl_interaction.duplex";
const TASK: &str = "CustomVoice";

#[derive(Clone)]
pub(super) struct Talker;

#[derive(Clone, Copy, PartialEq)]
struct Flags {
    partial: bool,
    close: bool,
    finish: bool,
}

struct Keys<'py> {
    partial: Bound<'py, PyAny>,
    close: Bound<'py, PyAny>,
    finish: Bound<'py, PyAny>,
    sanitize: Bound<'py, PyAny>,
    parse: Bound<'py, PyAny>,
}

impl<'py> Keys<'py> {
    fn load(py: Python<'py>) -> PyResult<Self> {
        let tts = py.import(format!("{MODEL}.sentence_tts"))?;
        Ok(Self {
            partial: tts.getattr("JOYAI_TTS_PARTIAL_KEY")?,
            close: tts.getattr("JOYAI_TTS_CLOSE_ONLY_KEY")?,
            finish: tts.getattr("JOYAI_TTS_FINISH_ON_NEXT_STOP_KEY")?,
            sanitize: tts.getattr("sanitize_spoken_text")?,
            parse: py
                .import(format!("{MODEL}.output_parser"))?
                .getattr("parse_action")?,
        })
    }
    fn flags(&self, info: &Bound<'py, PyDict>) -> PyResult<Flags> {
        let flag = |key: &Bound<'py, PyAny>| -> PyResult<bool> {
            Ok(info
                .get_item(key)?
                .map(|value| value.is_truthy())
                .transpose()?
                .unwrap_or(false))
        };
        Ok(Flags {
            partial: flag(&self.partial)?,
            close: flag(&self.close)?,
            finish: flag(&self.finish)?,
        })
    }

    fn spoken(&self, source: &Bound<'py, PyAny>, flags: Flags) -> PyResult<Option<String>> {
        if flags.close {
            return Ok(Some(String::new()));
        }
        let raw = output(source)?;
        let text = if flags.partial {
            // A sentence is already spoken text, without an action prefix.
            strip(&raw).to_owned()
        } else {
            let action = self.parse.call1((raw,))?;
            if !action.getattr("spoke")?.is_truthy()? {
                return Ok(None);
            }
            let body = action.getattr("text")?;
            if !body.is_truthy()? {
                return Ok(None);
            }
            self.sanitize.call1((body,))?.extract::<String>()?
        };
        Ok((!text.is_empty()).then_some(text))
    }

    fn replace_sentence(&self, info: &Bound<'py, PyDict>, finish: bool) -> PyResult<()> {
        let meta = PyDict::new(info.py());
        meta.set_item("replace_streaming_prompt", true)?;
        meta.set_item("replace_runtime_additional_information", true)?;
        meta.set_item("talker_prefill_offset", 0)?;
        meta.set_item("talker_text_offset", 0)?;
        if finish {
            meta.set_item(&self.finish, true)?
        }
        info.set_item("meta", meta)?;
        // An empty list deliberately replaces the prior sentence's tensor.
        for (section, key) in [("embed", "prefill"), ("hidden_states", "trailing_text")] {
            let values = PyDict::new(info.py());
            values.set_item(key, PyList::empty(info.py()))?;
            info.set_item(section, values)?;
        }
        Ok(())
    }
}

fn additional<'py>(input: Call<'_, 'py>, index: usize) -> PyResult<Bound<'py, PyDict>> {
    let item = prompt(input, index)?;
    Ok(get(&item, "additional_information")?
        .cast_into::<PyDict>()
        .unwrap_or_else(|_| PyDict::new(item.py())))
}

fn metadata<'py>(info: &Bound<'py, PyDict>, body: &str) -> PyResult<Bound<'py, PyDict>> {
    let py = info.py();
    let out = PyDict::new(py);
    out.set_item("task_type", vec![TASK])?;
    for (field, default) in [
        ("language", "Auto"),
        ("speaker", "Vivian"),
        ("instruct", ""),
    ] {
        let default = if field == "instruct" {
            None
        } else {
            first(info, field)?
        }
        .unwrap_or_else(|| PyString::new(py, default).into_any());
        let value = first(info, &format!("tts_{field}"))?.unwrap_or(default);
        out.set_item(field, PyList::new(py, [value.str()?])?)?;
    }
    out.set_item("text", vec![body])?;
    Ok(out)
}

fn validate<'py>(
    info: &Bound<'py, PyDict>,
    model: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let talker = attr(&model.getattr("hf_config")?, "talker_config")?;
    if talker.is_none() {
        return Err(PyValueError::new_err(
            "The target stage is not a Qwen3-TTS Talker.",
        ));
    }
    let speaker = get(info, "speaker")?.get_item(0)?.call_method0("lower")?;
    let name = strip(speaker.cast::<PyString>()?.to_str()?);
    let table = attr(&talker, "spk_id")?;
    if !name.is_empty() && table.is_truthy()? {
        for key in table.try_iter()? {
            if key?.call_method0("lower")?.eq(name)? {
                return Ok(talker);
            }
        }
    }
    let label = PyString::new(model.py(), name).repr()?;
    Err(client_error(
        model.py(),
        &format!("Unsupported speaker: {}", label.to_str()?),
    ))
}

// JoyAI needs encode(...,add_special_tokens=True), unlike the Fish
// tokenizer's callable interface. Match the destination layout exactly.
fn length<'py>(
    data: &Bound<'py, PyDict>,
    model: &Bound<'py, PyAny>,
    talker: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = data.py();
    let tokenizer = py
        .import("vllm.tokenizers")?
        .call_method1("cached_tokenizer_from_config", (model,))?;
    if tokenizer.is_none() {
        return Err(PyValueError::new_err(
            "The Qwen3-TTS Talker must have an initialized tokenizer.",
        ));
    }
    let tok = tokenizer.unbind();
    let tokenize =
        PyCFunction::new_closure(py, None, None, move |args, _| -> PyResult<Py<PyAny>> {
            let py = args.py();
            let opts = PyDict::new(py);
            opts.set_item("add_special_tokens", true)?;
            Ok(tok
                .bind(py)
                .call_method("encode", (args.get_item(0)?,), Some(&opts))?
                .unbind())
        })?;
    let kw = PyDict::new(py);
    for key in ["codec_language_id", "spk_is_dialect"] {
        kw.set_item(key, attr(talker, key)?)?;
    }
    super::super::models::estimate(data, TASK, tokenize, &kw)
}

impl EngineProcessor for Talker {
    fn call<'py>(&self, input: Call<'_, 'py>) -> PyResult<Bound<'py, PyList>> {
        let py = input.sources.py();
        let guard = Guard::capture(input)?;
        let watched = &[
            "speaker",
            "tts_speaker",
            "language",
            "tts_language",
            "tts_instruct",
        ];
        let stamp = PromptStamp::capture(input, guard.rows.len(), watched)?;
        let keys = Keys::load(py)?;
        let rows = (0..guard.rows.len())
            .map(|i| {
                let info = additional(input, i)?;
                let flags = keys.flags(&info)?;
                Ok((info, flags))
            })
            .collect::<PyResult<Vec<_>>>()?;
        let result = PyList::empty(py);
        for ((source, _), (info, flags)) in guard.rows.iter().zip(&rows) {
            let Some(text) = keys.spoken(source, *flags)? else {
                continue;
            };
            let model = input
                .target
                .ok_or_else(|| PyValueError::new_err("JoyAI requires a Talker model config"))?;
            let data = metadata(info, &text)?;
            let talker = validate(&data, model)?;
            let ids = PyList::new(py, [0])?;
            let tokens = if flags.close {
                ids.into_any()
            } else {
                let size = length(&data, model, &talker)?;
                ids.call_method1("__mul__", (size,))?
            };
            if flags.partial && !flags.close {
                keys.replace_sentence(&data, flags.finish)?
            }
            let out = PyDict::new(py);
            out.set_item("prompt_token_ids", tokens)?;
            out.set_item("additional_information", &data)?;
            out.set_item("model_intermediate_buffer", data.copy()?)?;
            result.append(out)?;
        }
        for (index, (_, flags)) in rows.iter().enumerate() {
            if keys.flags(&additional(input, index)?)? != *flags {
                return Err(PyRuntimeError::new_err(
                    "stale JoyAI sentence after a handoff change",
                ));
            }
        }
        stamp.check(input, guard.rows.len(), watched)?;
        guard.check()?;
        Ok(result)
    }
}
