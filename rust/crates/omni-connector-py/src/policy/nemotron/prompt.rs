// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use super::*;
use crate::policy::bridge::context::{Call, EngineProcessor};

#[derive(Clone, Copy)]
pub(super) enum Source {
    Thinker,
    Talker,
}

impl EngineProcessor for Source {
    fn call<'py>(&self, input: Call<'_, 'py>) -> PyResult<Bound<'py, PyList>> {
        let py = input.sources.py();
        let prompts = PyList::empty(py);
        let mut length = 1;
        if let (Self::Thinker, Some(hf)) = (self, input.target) {
            if attr(hf, "use_native_talker")?.is_truthy()? {
                length = speaker_len(hf)?;
            }
        }

        for source in input.sources.try_iter()? {
            let source = source?;
            if !attr(&source, "finished")?.is_truthy()? {
                continue;
            }
            let first = source.getattr("outputs")?.get_item(0)?;
            let mut ids = attr(&first, "cumulative_token_ids")?;
            if !ids.is_truthy()? {
                ids = attr(&first, "token_ids")?;
            }
            let row = PyDict::new(py);
            match self {
                Self::Thinker => {
                    let generated = tokens(&ids)?;
                    let prompt = attr(&source, "prompt_token_ids")?;
                    let logical = if prompt.is_none() {
                        0
                    } else {
                        prompt.len()?.saturating_sub(1)
                    };
                    let pad = pad_id(&attr(&source, "additional_information")?)?;
                    let info = PyDict::new(py);
                    info.set_item("nvc_text_timeline", timeline(py, logical, pad, &generated)?)?;
                    info.set_item("nvc_logical_prompt_len", logical)?;
                    info.set_item("nvc_frame_count", generated.len())?;
                    info.set_item("nvc_text_pad_id", pad)?;
                    row.set_item("additional_information", info)?;
                }
                Self::Talker => {
                    length = if ids.is_none() { 1 } else { ids.len()?.max(1) };
                    row.set_item("additional_information", py.None())?;
                }
            }
            row.set_item(
                "prompt_token_ids",
                PyList::new(py, [0])?.call_method1("__mul__", (length,))?,
            )?;
            row.set_item("multi_modal_data", py.None())?;
            row.set_item("mm_processor_kwargs", py.None())?;
            prompts.append(row)?;
        }
        Ok(prompts)
    }
}
