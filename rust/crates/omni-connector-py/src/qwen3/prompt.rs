// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Token-only orchestrator prompts and the equivalent DFlash metadata.

use super::*;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

// Count successful placeholder sizing, independently of worker publication.
// The two Qwen3-Omni downstream stage IDs are stable. Keep all other calls
// unattributed, including the legacy one-argument binding.
static PREWARM: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

#[pyfunction]
pub(super) fn prewarm_prompt_counts() -> HashMap<&'static str, u64> {
    HashMap::from([
        ("unattributed", PREWARM[0].load(Relaxed)),
        ("target_1", PREWARM[1].load(Relaxed)),
        ("target_2", PREWARM[2].load(Relaxed)),
    ])
}

const IM_START: i64 = 151644;
const USER: i64 = 872;
const ASSISTANT: i64 = 77091;

/// Match the Talker prompt layout. Every user turn contributes its entire
/// span; the final assistant turn contributes nine fixed control tokens.
pub(crate) fn prompt_len(prompt: &[i64], output_len: usize) -> PyResult<usize> {
    let mut starts = prompt
        .iter()
        .enumerate()
        .filter_map(|(i, &id)| (id == IM_START).then_some(i))
        .peekable();
    let mut total = 0;
    while let Some(start) = starts.next() {
        let role = prompt.get(start + 1).ok_or_else(|| {
            pyo3::exceptions::PyIndexError::new_err("missing role after Qwen3 im_start")
        })?;
        match *role {
            USER => total += starts.peek().copied().unwrap_or(prompt.len() + output_len) - start,
            ASSISTANT if starts.peek().is_none() => total += 9,
            _ => {}
        }
    }
    Ok(total)
}

/// Size the initial placeholder using the same rule as Talker. Preserve
/// the orchestrator's fallback for malformed prompts such as a final
/// im_start without a role. No input here belongs to a live token cursor.
#[pyfunction]
#[pyo3(signature=(prompt,*,target=None))]
pub(super) fn prewarm_prompt_length(
    prompt: &Bound<'_, PyAny>,
    target: Option<&Bound<'_, PyAny>>,
) -> PyResult<usize> {
    let size = prompt
        .extract::<Vec<i64>>()
        .and_then(|ids| prompt_len(&ids, 0));
    let length = match size {
        Ok(value) => value.max(1),
        Err(error) if error.is_instance_of::<pyo3::exceptions::PyIndexError>(prompt.py()) => {
            prompt.len()?.max(1)
        }
        Err(error) => return Err(error),
    };
    let slot = target
        .filter(|id| id.is_exact_instance_of::<PyInt>())
        .and_then(|id| id.extract::<usize>().ok())
        .filter(|id| matches!(id, 1 | 2))
        .unwrap_or(0);
    PREWARM[slot].fetch_add(1, Relaxed);
    Ok(length)
}

#[derive(Default)]
pub(crate) struct TokenOnly {
    // Streaming orchestrator snapshots are cumulative, including the next
    // segment's prompt tail if the request has already been resumed.
    offsets: HashMap<String, (usize, usize)>,
}

impl TokenOnly {
    pub(super) fn clear(&mut self, stream: &str) {
        self.offsets.remove(stream);
    }

    pub(crate) fn build<'py>(
        &mut self,
        sources: &Bound<'py, PyAny>,
        prompt: Option<&Bound<'py, PyAny>>,
        streaming: bool,
        new_prompt_len: usize,
    ) -> PyResult<Bound<'py, PyList>> {
        let py = sources.py();
        let result = PyList::empty(py);
        for (index, source) in sources.try_iter()?.enumerate() {
            let source = source?;
            let output = source.getattr("outputs")?.get_item(0)?;
            let ids = token_ids(&source.getattr("prompt_token_ids")?)?;
            let generated = token_ids(&output.getattr("cumulative_token_ids")?)?;
            let length = if streaming {
                let rid = attr(&source, "request_id")?;
                let key = if rid.is_none() {
                    format!("idx-{index}")
                } else {
                    rid.str()?.to_string()
                };
                let (prior_prompt, prior_generated) =
                    self.offsets.get(&key).copied().unwrap_or_default();
                let end = ids.len().saturating_sub(new_prompt_len);
                let length = prompt_len(
                    &ids[prior_prompt.min(end)..end],
                    generated.len().saturating_sub(prior_generated),
                )?;
                if attr(&source, "finished")?.is_truthy()? {
                    self.clear(&key);
                } else {
                    self.offsets.insert(key, (end, generated.len()));
                }
                length
            } else {
                prompt_len(&ids, generated.len())?
            };
            let voice = PyDict::new(py);
            if let Some(p) = prompt {
                let item = if p.is_instance_of::<PyList>() && index < p.len()? {
                    p.get_item(index)?
                } else {
                    p.clone()
                };
                let info = get(&item, "additional_information")?;
                for field in ["speaker", "language"] {
                    let data = get(&info, field)?;
                    if data.is_instance_of::<PyList>() && !data.is_empty()? {
                        voice.set_item(field, data)?;
                    }
                }
            }
            result.append(fields!(py,
                "prompt_token_ids" => vec![0_i64; length],
                "additional_information" => (!voice.is_empty()).then_some(voice),
                "multi_modal_data" => py.None(),
                "mm_processor_kwargs" => py.None()
            ))?;
        }
        Ok(result)
    }
}
