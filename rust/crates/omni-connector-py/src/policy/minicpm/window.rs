// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Plan a MiniCPM-o streaming update without borrowing the scheduler's
//! mutable Request. Only 4.5's streaming builder declares this hook.

use super::*;
use pyo3::types::PyBool;

#[pyclass(frozen, module = "_omni_shm")]
pub(super) struct PromptPlanner {
    window: Option<Window>,
}

struct Window {
    limit: usize,
    full_attention: bool,
}

fn size(value: &Bound<'_, PyAny>) -> PyResult<usize> {
    if value.is_truthy()? {
        integer(value).map_err(|_| PyValueError::new_err("invalid Talker capacity"))
    } else {
        Ok(0)
    }
}

impl Window {
    fn read(model: &Bound<'_, PyAny>) -> PyResult<Option<Self>> {
        let path = attr(model, "custom_process_next_stage_input_func")?;
        if path.is_none() {
            return Ok(None);
        }
        let path = path.extract::<String>()?;
        if path != STREAM {
            if !matches!(
                crate::policy::registry::policy_hooks().get(path.as_str()),
                Some(&"full" | &"stream")
            ) {
                return Err(PyValueError::new_err(
                    "unknown rust_full streaming processor",
                ));
            }
            return Ok(None);
        }
        if !attr(model, "hf_config_name")?.eq("tts_config")? {
            return Ok(None);
        }
        let hf = attr(model, "hf_config")?;
        let section = attr(&hf, "tts_config")?;
        let cfg = if section.is_none() { hf } else { section };
        let map = delta::mapping(&cfg)?;
        let field = |name| {
            if map {
                get(&cfg, name)
            } else {
                attr(&cfg, name)
            }
        };
        if !matches!(
            field("model_type")?.extract::<Option<String>>()?.as_deref(),
            Some("conditional_chattts" | "minicpmtts")
        ) {
            return Ok(None);
        }
        let attention = field("attention_type")?.extract::<Option<String>>()?;
        let full_attention = match attention.as_deref() {
            None | Some("full_attention") => true,
            Some("sliding_recompute") => false,
            _ => return Ok(None),
        };
        let model = size(&attr(model, "max_model_len")?)?;
        let positional = size(&field("max_position_embeddings")?)?;
        let limit = if model == 0 || positional == 0 {
            model.max(positional)
        } else {
            model.min(positional)
        };
        Ok(Some(Self {
            limit,
            full_attention,
        }))
    }
}

#[pyclass(frozen, get_all, module = "_omni_shm")]
pub(super) struct PromptUpdate {
    replace: bool,
    recompute: bool,
    previous_codes: Vec<i64>,
    // None means no token edit. Keep the pre-update length and identity
    // checks on the scheduler, including its speculative sample reserve.
    prompt: Option<Py<PyList>>,
    projected: usize,
}

fn number(obj: &Bound<'_, PyAny>) -> Option<i64> {
    if !obj.is_instance_of::<PyInt>() || obj.is_instance_of::<PyBool>() {
        return None;
    }
    obj.extract().ok()
}
fn length(obj: &Bound<'_, PyAny>) -> Option<usize> {
    number(obj).filter(|n| *n > 0).map(|n| n as usize)
}
fn flag(obj: &Bound<'_, PyAny>) -> bool {
    obj.is(PyBool::new(obj.py(), true))
}

#[pymethods]
impl PromptPlanner {
    #[new]
    fn new(model_config: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            window: Window::read(model_config)?,
        })
    }

    #[getter]
    fn active(&self) -> bool {
        self.window.is_some()
    }

    #[allow(clippy::too_many_arguments)]
    fn plan(
        &self,
        previous: &Bound<'_, PyAny>,
        payload: &Bound<'_, PyDict>,
        prompt_len: usize,
        computed: usize,
        placeholders: usize,
        output: Vec<i64>,
        scheduler_limit: usize,
        sample_room: usize,
    ) -> PyResult<Option<PromptUpdate>> {
        let Some(window) = &self.window else {
            return Ok(None);
        };
        if !flag(&get(payload, "native_duplex")?) {
            return Ok(None);
        }
        if payload
            .get_item("ids")?
            .is_some_and(|value| !value.is_instance_of::<PyDict>())
        {
            return Err(PyValueError::new_err("invalid Talker streaming ids"));
        }
        let prior = get(previous, "meta")?;
        let meta = get(payload, "meta")?;
        let before = number(&get(&prior, "streaming_condition_seq")?);
        let after = number(&get(&meta, "streaming_condition_seq")?);
        let seq = before
            .filter(|n| after.is_some() && n.checked_add(1) == after)
            .ok_or_else(|| {
                PyValueError::new_err("native Talker streaming_condition_seq must advance by one")
            })?;
        let managed = get(&meta, "next_stage_generation_tokens")?;
        let reserve = if meta.contains("next_stage_generation_tokens")? {
            length(&managed).ok_or_else(|| {
                PyValueError::new_err("next_stage_generation_tokens must be a positive integer")
            })?
        } else {
            0
        };
        let declared = length(&get(&meta, "next_stage_prompt_len")?);
        let controlled = window.limit > 0 && reserve > 0;
        let mut width = declared.unwrap_or(0);
        if controlled {
            if width == 0 {
                return Err(PyValueError::new_err(
                    "capacity-managed streaming prompt requires a positive next_stage_prompt_len",
                ));
            }
            if width.saturating_add(reserve) > window.limit {
                return Err(PyValueError::new_err(
                    "fresh streaming prompt plus generation reserve exceeds max_model_len",
                ));
            }
        }
        let explicit = flag(&get(&meta, "replace_streaming_prompt")?);
        if window.full_attention && !explicit && reserve == 0 {
            return Err(PyValueError::new_err("capacity-triggered streaming prompt recompute requires a positive generation reserve"));
        }
        let overflow =
            controlled && computed.saturating_add(width).saturating_add(reserve) > window.limit;
        let recompute = !explicit && (!window.full_attention || overflow);
        let confirmed = if recompute {
            if !controlled {
                return Err(PyValueError::new_err("streaming prompt window requires a positive generation reserve and max_model_len"));
            }
            let previous_len=length(&get(&prior,"next_stage_prompt_len")?).filter(|_|seq>=0)
                .ok_or_else(||PyValueError::new_err("streaming prompt recompute requires condition lengths and monotonic sequence metadata"))?;
            let confirmed = computed.saturating_sub(placeholders);
            let retained = confirmed
                .checked_sub(prompt_len)
                .ok_or_else(|| {
                    PyValueError::new_err(
                        "confirmed streaming output ends before the current condition",
                    )
                })?
                .min(output.len());
            // A turn-end codec run can use 4 × the 26-token segment budget.
            if retained >= reserve.max(104) {
                return Err(PyValueError::new_err(
                    "streaming prompt recompute retained too many codec tokens",
                ));
            }
            width = previous_len.saturating_add(retained).saturating_add(width);
            if width.saturating_add(reserve) > window.limit {
                return Err(PyValueError::new_err(
                    "sliding streaming prompt plus generation reserve exceeds max_model_len",
                ));
            }
            retained
        } else {
            computed.saturating_sub(prompt_len).min(output.len())
        };
        // An explicit replacement requires a declared positive length.
        // A legacy ids.prompt alone sizes only an append.
        let replace = (explicit || recompute) && width > 0;
        if width == 0 {
            let prompt = get(&get(payload, "ids")?, "prompt")?;
            if prompt.is_truthy()? {
                width = crate::qwen3::prompt::prompt_len(&prompt.extract::<Vec<i64>>()?, 0)?.max(1);
            }
        }
        // The scheduler removes speculative placeholders before the hook.
        // An append can reuse only an already computed, materialized prefix.
        if !replace
            && width > 0
            && (placeholders != 0 || computed < prompt_len || computed - prompt_len > output.len())
        {
            return Err(PyValueError::new_err(
                "streaming prompt append requires a confirmed token prefix",
            ));
        }
        let mut previous_codes = output;
        previous_codes.truncate(confirmed);
        let projected = if replace {
            width
        } else {
            prompt_len.saturating_add(confirmed).saturating_add(width)
        };
        if width > 0
            && scheduler_limit > 0
            && projected.saturating_add(sample_room) > scheduler_limit
        {
            return Err(PyValueError::new_err(
                "streaming prompt exceeds scheduler max_model_len",
            ));
        }
        let prompt = if width == 0 {
            None
        } else {
            Some(
                PyList::new(payload.py(), [0])?
                    .call_method1("__mul__", (width,))?
                    .cast_into::<PyList>()?
                    .unbind(),
            )
        };
        Ok(Some(PromptUpdate {
            prompt,
            previous_codes,
            replace,
            recompute,
            projected,
        }))
    }
}
