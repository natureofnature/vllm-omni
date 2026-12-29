// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

mod memory;
mod render;

use super::*;
use memory::Memory;

const MODEL: &str = "vllm_omni.model_executor.models.joyai_vl_interaction.duplex.prompt";

#[derive(Clone)]
pub(super) struct Asr;

struct Headers {
    query: String,
    video: String,
    history: String,
    default: String,
}

impl Headers {
    fn load(py: Python<'_>) -> PyResult<Self> {
        let prompts =
            py.import("vllm_omni.model_executor.models.joyai_vl_interaction.duplex.prompts")?;
        Ok(Self {
            query: prompts.getattr("USER_QUERY_HEADER")?.extract()?,
            video: prompts.getattr("VIDEO_HISTORY_HEADER")?.extract()?,
            history: prompts.getattr("QA_HISTORY_HEADER")?.extract()?,
            default: prompts.getattr("DEFAULT_SYSTEM_PROMPT")?.extract()?,
        })
    }

    fn query(&self, text: &str) -> String {
        if text.is_empty() {
            String::new()
        } else {
            format!("{}\n{text}", self.query)
        }
    }
}

fn transcript(source: &Bound<'_, PyAny>) -> PyResult<String> {
    let raw = output(source)?;
    // Qwen3-ASR may repeat the language marker. The final segment wins.
    let tail = raw
        .rsplit_once("<asr_text>")
        .map_or(raw.as_str(), |(_, t)| t);
    Ok(tail
        .replace("</asr_text>", "")
        .split(whitespace)
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join(" "))
}

fn deferred<'py>(info: &Bound<'py, PyDict>) -> PyResult<Bound<'py, PyDict>> {
    let raw = get(info, "deferred_multi_modal_data")?;
    let mm = PyDict::new(info.py());
    if raw.is_truthy()? {
        for key in ["image", "video"] {
            let value = raw.call_method1("get", (key,))?;
            if value.is_truthy()? {
                mm.set_item(key, value)?
            }
        }
    }
    Ok(mm)
}

fn simple(system: &str, mut user: String, mm: &Bound<'_, PyDict>) -> PyResult<String> {
    for key in ["image", "video"] {
        if let Some(items) = mm.get_item(key)? {
            let marker = format!("<|vision_start|><|{key}_pad|><|vision_end|>");
            let count = items.len()?;
            user.try_reserve(marker.len().saturating_mul(count))
                .map_err(|_| PyValueError::new_err("too many JoyAI visual placeholders"))?;
            for _ in 0..count {
                user.push_str(&marker)
            }
        }
    }
    Ok(format!("<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"))
}

impl EngineProcessor for Asr {
    fn call<'py>(&self, input: Call<'_, 'py>) -> PyResult<Bound<'py, PyList>> {
        let py = input.sources.py();
        let guard = Guard::capture(input)?;
        let watched = &[
            "joyai_system_prompt",
            "joyai_prompt_context",
            "joyai_prompt_budget",
            "joyai_delegation_context",
        ];
        let stamp = PromptStamp::capture(input, guard.rows.len(), watched)?;
        let headers = Headers::load(py)?;
        let results = PyList::empty(py);
        for (index, (source, _)) in guard.rows.iter().enumerate() {
            let request = prompt(input, index)?;
            let raw = get(&request, "additional_information")?;
            let info = if raw.is_truthy()? {
                raw.cast_into::<PyDict>()?
            } else {
                PyDict::new(py)
            };
            let system = match first(&info, "joyai_system_prompt")? {
                Some(value) => value.str()?.to_str()?.to_owned(),
                None => headers.default.clone(),
            };
            let delegate = get(&info, "joyai_delegation_context")?;
            if !delegate.is_none() && !delegate.is_instance_of::<PyString>() {
                return Err(client_error(
                    py,
                    "joyai_delegation_context must be a string",
                ));
            }
            let query = headers.query(&transcript(source)?);
            let mut visuals = deferred(&info)?;
            let row = PyDict::new(py);
            if let Some(context) = info.get_item("joyai_prompt_context")? {
                let memory = Memory::validate(&context, &info, &visuals)?;
                let processor = py
                    .import("vllm.transformers_utils.processor")?
                    .call_method1("cached_processor_from_config", (input.target,))?;
                let (body, images) = memory.fit(&processor, &headers, &query, &delegate)?;
                row.set_item("prompt", body)?;
                // Session layout accounts only for retained image positions.
                visuals = PyDict::new(py);
                if !images.is_empty() {
                    visuals.set_item("image", images)?
                }
            } else {
                row.set_item("prompt", simple(&system, query, &visuals)?)?;
            }
            if input.multimodal && !visuals.is_empty() {
                row.set_item("multi_modal_data", visuals)?
            }
            for key in ["mm_processor_kwargs", "cache_salt"] {
                if let Some(value) = request.get_item(key)? {
                    if !value.is_none() {
                        row.set_item(key, value)?
                    }
                }
            }
            results.append(row)?;
        }
        stamp.check(input, guard.rows.len(), watched)?;
        guard.check()?;
        Ok(results)
    }
}
