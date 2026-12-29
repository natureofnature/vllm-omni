// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use super::*;

const HISTORY: &str = "vllm_omni.model_executor.models.aura_omni.duplex.history";
const TOOLS: &str = "vllm_omni.model_executor.models.aura_omni.duplex.tools_utils";

#[derive(Clone)]
pub(super) struct Asr;

impl EngineProcessor for Asr {
    fn call<'py>(&self, input: Call<'_, 'py>) -> PyResult<Bound<'py, PyList>> {
        let guard = Guard::capture(input)?;
        let prompts = paired(&guard, input.prompt)?;
        let owners = Owners::capture(&guard, &prompts)?;
        let rows = guard
            .rows
            .iter()
            .zip(prompts)
            .map(|((source, _), prompt)| Row::new(Transcript::Live(source.clone()), prompt))
            .collect::<PyResult<Vec<_>>>()?;
        prepare(&rows, input, &guard, || owners.check(&guard, input))
    }
}

pub(super) enum Transcript<'py> {
    Live(Bound<'py, PyAny>),
    Judged(String),
}

pub(super) struct Row<'py> {
    source: Transcript<'py>,
    prompt: Bound<'py, PyDict>,
    info: Bound<'py, PyDict>,
    session: Option<String>,
    duplex: bool,
}

fn session_id(info: &Bound<'_, PyDict>) -> PyResult<Option<String>> {
    let mut raw = get(info, "session_id")?;
    if !raw.is_truthy()? {
        raw = get(info, "aura_session_id")?
    }
    Ok(match raw.cast::<PyString>() {
        Ok(text) if !text.to_str()?.is_empty() => Some(text.to_str()?.to_owned()),
        _ => None,
    })
}

impl<'py> Row<'py> {
    pub(super) fn new(source: Transcript<'py>, prompt: Bound<'py, PyDict>) -> PyResult<Self> {
        let info = additional(&prompt)?;
        let session = session_id(&info)?;
        let duplex = session.is_some() && get(&info, "aura_duplex")?.is_truthy()?;
        Ok(Self {
            source,
            prompt,
            info,
            session,
            duplex,
        })
    }
    fn current(&self) -> PyResult<bool> {
        let info = additional(&self.prompt)?;
        Ok(session_id(&info)? == self.session
            && (self.session.is_some() && get(&info, "aura_duplex")?.is_truthy()?) == self.duplex)
    }
    fn history(&self) -> Option<&str> {
        self.session.as_deref().filter(|_| self.duplex)
    }
}

// Capture all owners before any model call. A repeated session observes
// earlier rows through one working history. A call that changes a turn or
// closes a session must never be retried against its replacement.
pub(super) fn prepare<'py>(
    rows: &[Row<'py>],
    input: Call<'_, 'py>,
    guard: &Guard<'py>,
    validate: impl Fn() -> PyResult<()>,
) -> PyResult<Bound<'py, PyList>> {
    let py = input.sources.py();
    let mut epochs = HashMap::new();
    for id in rows.iter().filter_map(Row::history) {
        if !epochs.contains_key(id) {
            epochs.insert(
                id,
                py.import(HISTORY)?.call_method1("acquire_epoch", (id,))?,
            );
        }
    }
    for pass in 0..2 {
        validate()?;
        guard.check()?;
        let mut sessions = HashMap::new();
        for (&id, epoch) in &epochs {
            sessions.insert(
                id,
                py.import(HISTORY)?
                    .call_method1("snapshot_history", (id, epoch))?,
            );
        }
        let output = PyList::empty(py);
        for row in rows {
            let working = row
                .history()
                .map(|id| sessions[id].getattr("working"))
                .transpose()?;
            output.append(render(row, working.as_ref(), input)?)?;
        }
        for row in rows {
            if !row.current()? {
                return Err(PyRuntimeError::new_err(
                    "AURA handoff changed sessions during prompt construction",
                ));
            }
        }
        validate()?;
        guard.check()?;
        if sessions.is_empty() {
            return Ok(output);
        }
        let module = py.import(HISTORY)?;
        let snapshots = PyList::new(py, sessions.values())?;
        match module.call_method1("commit_histories", (snapshots,)) {
            Ok(_) => return Ok(output),
            Err(error)
                if pass == 0 && error.is_instance(py, &module.getattr("HistoryConflictError")?) =>
            {
                continue
            }
            Err(error) => return Err(error),
        }
    }
    unreachable!("the second attempt always returns")
}

fn video_limit<'py>(
    py: Python<'py>,
    target: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    if let Some(model) = target {
        let mm = model.getattr("multimodal_config")?;
        if !mm.is_none() {
            let video = get(&mm.getattr("limit_per_prompt")?, "video")?;
            if mm.getattr("language_model_only")?.is_truthy()?
                || (!video.is_none() && !video.getattr("count")?.is_none())
            {
                return mm.call_method1("get_limit_per_prompt", ("video",));
            }
        }
    }
    py.import("vllm.model_executor.models.qwen3_vl")?
        .getattr("Qwen3VLProcessingInfo")?
        .getattr("default_mm_limits")?
        .get_item("video")
}

fn vision<'py>(row: &Row<'py>) -> PyResult<Bound<'py, PyDict>> {
    let mm = PyDict::new(row.info.py());
    for data in [
        get(&row.prompt, "multi_modal_data")?,
        get(&row.info, "deferred_multi_modal_data")?,
    ] {
        if let Ok(source) = data.cast::<PyDict>() {
            for key in ["video", "image"] {
                if let Some(value) = source.get_item(key)? {
                    mm.set_item(key, value)?
                }
            }
        }
    }
    Ok(mm)
}

fn render<'py>(
    row: &Row<'py>,
    history: Option<&Bound<'py, PyAny>>,
    input: Call<'_, 'py>,
) -> PyResult<Bound<'py, PyDict>> {
    let py = row.info.py();
    let settings = py.import(SETTINGS)?;
    let info = &row.info;
    let system = match first(info, "aura_system_prompt")? {
        Some(value) => value.str()?.to_str()?.to_owned(),
        None => settings.getattr("DEFAULT_AURA_SYSTEM_PROMPT")?.extract()?,
    };
    let transcript = match &row.source {
        Transcript::Live(output) => text::transcript(output, info)?,
        Transcript::Judged(text) => text.clone(),
    };
    let mm = vision(row)?;
    let tool = get(info, "aura_tool_followup")?.is_truthy()?;
    let two_token = get(info, "aura_two_token")?.is_truthy()?;
    let mut video_pad = mm.contains("video")?;
    let mut prefix = String::new();
    if let Some(history) = history {
        history.call_method1("set_video_limit", (video_limit(py, input.target)?,))?;
        let video = get(&mm, "video")?;
        let current = if let Ok(items) = video.cast::<PyList>() {
            if items.len() == 1 && items.get_item(0)?.is_instance_of::<PyTuple>() {
                Some(items.get_item(0)?)
            } else {
                None
            }
        } else {
            None
        };
        if !tool {
            let pending = history.getattr("pending_user")?;
            if !pending.is_none() {
                settings.getattr("logger")?.call_method1(
                    "info",
                    (
                        "[asr2aura] pending_overwrite prior_pending_len=%d",
                        pending.len()?,
                    ),
                )?;
            }
            history.call_method1("begin_user_turn", (&transcript, current.as_ref()))?;
        }
        let kwargs = PyDict::new(py);
        kwargs.set_item("think_prefix", two_token)?;
        prefix = history
            .call_method("render_prefix", (), Some(&kwargs))?
            .extract()?;
        let retained = history
            .call_method0("retained_videos")?
            .cast_into::<PyList>()?;
        if !retained.is_empty() {
            video_pad = current.is_some()
        }
        if let Some(clip) = current {
            retained.append(clip)?
        }
        if !retained.is_empty() {
            mm.set_item("video", retained)?
        }
    }

    // Retained clips already have pads in the prefix. This user block
    // describes only the current clip, or an image when no clip is due.
    let marker = if video_pad {
        "<|vision_start|><|video_pad|><|vision_end|>"
    } else if mm.contains("image")? {
        "<|vision_start|><|image_pad|><|vision_end|>"
    } else {
        ""
    };
    let user = if tool {
        String::new()
    } else {
        format!("<|im_start|>user\n{marker}{transcript}<|im_end|>\n")
    };
    let tools = get(info, "aura_tools")?;
    let tools = if tools.is_truthy()? {
        tools
    } else {
        PyList::empty(py).into_any()
    };
    let block: String = py
        .import(TOOLS)?
        .call_method1("build_tools_block", (tools,))?
        .extract()?;
    let system = if block.is_empty() {
        system
    } else {
        format!("{block}\n\n{system}")
    };
    let think: String = if two_token {
        settings.getattr("AURA_V2_EMPTY_THINK_PREFIX")?.extract()?
    } else {
        String::new()
    };
    let result = PyDict::new(py);
    result.set_item(
        "prompt",
        format!(
            "<|im_start|>system\n{system}<|im_end|>\n{prefix}{user}<|im_start|>assistant\n{think}"
        ),
    )?;
    if let Some(id) = &row.session {
        let copy = info.copy()?;
        copy.set_item("session_id", id)?;
        copy.set_item("aura_duplex", row.duplex)?;
        result.set_item("additional_information", copy)?;
    }
    if input.multimodal {
        result.set_item("multi_modal_data", mm)?
    }
    if let Some(kwargs) = row.prompt.get_item("mm_processor_kwargs")? {
        if !kwargs.is_none() {
            result.set_item("mm_processor_kwargs", kwargs)?
        }
    }
    Ok(result)
}
