// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use super::*;
use crate::qwen3::{prompt::TokenOnly, Qwen3Policy};

pub(super) fn construct(path: &str, config: Config<'_, '_>) -> PyResult<Box<dyn StagePolicy>> {
    let spec = attr(config.vllm, "speculative_config")?;
    let dflash = !spec.is_none() && attr(&spec, "method")?.eq("dflash")?;
    let static_weights = !config.vllm.is_none()
        && attr(config.vllm, "weight_transfer_config")?.is_none()
        && attr(config.vllm, "lora_config")?.is_none();
    Ok(Box::new(Qwen3Policy::new(
        path.rsplit('.').next().unwrap_or_default(),
        config.model,
        config.extra,
        dflash,
        static_weights,
    )?))
}

impl StagePolicy for Qwen3Policy {
    fn build<'py>(&mut self, step: Step<'_, 'py>) -> PyResult<Payload<'py>> {
        self.build(
            step.output,
            step.request,
            step.finished,
            step.chunk_index,
            step.new_token_ids,
        )
    }

    fn defer(&mut self, stream: &str, payload: &Bound<'_, PyDict>) -> PyResult<bool> {
        self.defer(stream, payload)
    }

    fn reset_segment(&mut self, stream: &str) {
        self.reset_segment(stream)
    }

    fn clear(&mut self, stream: &str) {
        self.clear(stream)
    }

    fn discard_prefill(&mut self, stream: &str) {
        self.discard_prefill(stream)
    }

    fn replace_keys(&self) -> &'static [&'static str] {
        self.replace_keys()
    }
}

pub(super) fn input() -> Box<dyn InputTransform> {
    Box::<TokenOnly>::default()
}

impl InputTransform for TokenOnly {
    fn transform<'py>(
        &mut self,
        sources: &Bound<'py, PyAny>,
        prompt: Option<&Bound<'py, PyAny>>,
        streaming: bool,
        new_prompt_len: Option<usize>,
    ) -> PyResult<Bound<'py, PyList>> {
        self.build(
            sources,
            prompt,
            streaming,
            new_prompt_len.unwrap_or_default(),
        )
    }
}
