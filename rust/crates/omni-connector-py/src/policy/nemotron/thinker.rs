// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use super::*;
use pyo3::types::PyBool;

#[derive(Default)]
struct Cursor {
    shipped: usize,
    generated: Vec<i64>,
}

pub(super) struct Timeline {
    torch: Py<PyModule>,
    native: bool,
    sessions: HashMap<String, Cursor>,
}

impl Timeline {
    pub(super) fn new(torch: Py<PyModule>, native: bool) -> Self {
        Self {
            torch,
            native,
            sessions: HashMap::new(),
        }
    }
}

fn prompt_length(step: &Step<'_, '_>) -> PyResult<usize> {
    if step.history.is_some() {
        return step.request.getattr("prompt_token_count")?.extract();
    }
    let prompt = attr(step.request, "prompt_token_ids")?;
    if prompt.is_none() {
        Ok(0)
    } else {
        prompt.len()
    }
}

impl StagePolicy for Timeline {
    fn consumes_tokens(&self) -> bool {
        true
    }

    fn drips(&self) -> bool {
        self.native
    }
    fn terminal_backlog(&self, stream: &str) -> usize {
        self.sessions.get(stream).map_or(0, |state| {
            if self.native && !state.generated.is_empty() {
                // Duplex anchors the generated tokens after one text PAD.
                (state.generated.len() + 1).saturating_sub(state.shipped)
            } else {
                0
            }
        })
    }

    fn clear(&mut self, stream: &str) {
        self.sessions.remove(stream);
    }

    fn build<'py>(&mut self, step: Step<'_, 'py>) -> PyResult<Payload<'py>> {
        let py = step.request.py();
        let stream = step
            .request
            .getattr("external_req_id")?
            .extract::<String>()?;
        let info = request_info(step.request)?;
        // Unlike meta, duplex travels through EngineCore as one scalar
        // dictionary. Older flattened records can also carry a dotted key.
        let group = additional(&info, "duplex")?;
        let plane = if !info.is_instance_of::<PyDict>() && group.is_none() {
            additional(&info, "duplex.data_plane")?
        } else {
            get(&group, "data_plane")?
        };
        let duplex = plane.is(PyBool::new(py, true));
        let logical = if duplex {
            1
        } else {
            prompt_length(&step)?.saturating_sub(1)
        };
        let pad = pad_id(&info)?;
        let state = self.sessions.get(&stream);
        let previous = state
            .filter(|_| duplex)
            .map_or(&[][..], |s| s.generated.as_slice());
        // The pump lends the exact post-verification delta, even for an
        // empty frame, a fresh segment, or a synthetic terminal operation.
        // Only a direct replay without an explicit step infers a suffix.
        let replay;
        let delta = if let (Some(history), Some(accepted)) = (step.history, step.accepted) {
            if !history.ends_with(accepted) {
                return Err(PyValueError::new_err(
                    "accepted tokens do not match the Thinker history",
                ));
            }
            if duplex {
                accepted
            } else {
                history
            }
        } else if let (true, Some(snapshot)) = (duplex, step.new_token_ids) {
            replay = tokens(snapshot)?;
            &replay[..]
        } else {
            replay = tokens(&attr(step.request, "output_token_ids")?)?;
            if !duplex {
                &replay[..]
            } else if replay.len() > previous.len() && replay.starts_with(previous) {
                &replay[previous.len()..]
            } else {
                &replay[replay.len().saturating_sub(1)..]
            }
        };
        let last = state.map_or(0, |s| s.shipped);
        let base = logical.max(last);
        let mut length = logical + previous.len() + delta.len();
        if duplex && self.native {
            length = length.min(base + 1);
        }
        if state.is_some() && length <= last && !step.finished {
            return Ok(None);
        }
        let sent = (length - logical).min(previous.len());
        let ids = PyDict::new(py);
        let all = timeline(py, logical, pad, &previous[..sent])?;
        all.call_method1("extend", (&delta[..length - logical - sent],))?;
        ids.set_item("all", all)?;
        ids.set_item("prompt", [0])?;
        let meta = PyDict::new(py);
        meta.set_item("override_keys", [("ids", "all")])?;
        meta.set_item(
            "finished",
            Torch(self.torch.bind(py)).flag(step.finished && !duplex)?,
        )?;
        meta.set_item("num_processed_tokens", logical)?;
        meta.set_item("codec_streaming", duplex)?;
        if duplex {
            meta.set_item("request_id", &stream)?;
        } else {
            let budget = attr(&attr(step.request, "sampling_params")?, "max_tokens")?;
            if !budget.is_none() {
                meta.set_item(
                    "expected_total_tokens",
                    logical as i128 + i128::from(int(&budget)?),
                )?;
            }
        }
        // A native duplex prompt already covers the entire speaker prefill.
        // Any per-chunk override would shrink it before the first decode.
        if !self.native {
            meta.set_item("next_stage_prompt_len", 1)?;
        } else if !duplex {
            meta.set_item("next_stage_prompt_len", length.saturating_sub(base).max(1))?;
        }
        let packet = PyDict::new(py);
        packet.set_item("ids", ids)?;
        packet.set_item("meta", meta)?;

        let next = self.sessions.entry(stream).or_default();
        next.shipped = length;
        if duplex {
            next.generated.extend_from_slice(delta);
        } else {
            next.generated.clear();
        }
        Ok(Some(packet))
    }
}
