// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Worker-side model calls. Include failed calls in the timings. Keep all
//! keys out of other profiles' reports and the measured Qwen control.

use pyo3::PyResult;
use std::time::Instant;

pub(super) enum Tool {
    Tokenizer,
    Decode,
    Scrubber,
    Scrub,
    Copy,
    Lexemes,
    Words,
    Markdown,
    Number,
    Period,
    Caption,
}

const NAMES: [&str; Tool::Caption as usize + 1] = [
    "ming_tokenizer_loads",
    "ming_detokenize_calls",
    "ming_scrubber_creations",
    "ming_scrubber_feeds",
    "ming_scrubber_copies",
    "ming_lexeme_scans",
    "ming_word_scans",
    "ming_markdown_calls",
    "ming_number_checks",
    "ming_period_calls",
    "ming_caption_calls",
];

#[derive(Clone, Copy, Default)]
pub(in crate::policy) struct Metrics {
    calls: [usize; NAMES.len()],
    elapsed: usize,
}
impl Metrics {
    pub(super) fn measure<T>(
        &mut self,
        tool: Tool,
        action: impl FnOnce() -> PyResult<T>,
    ) -> PyResult<T> {
        let start = Instant::now();
        let value = action();
        self.calls[tool as usize] += 1;
        self.elapsed = self
            .elapsed
            .saturating_add(start.elapsed().as_nanos().min(usize::MAX as u128) as usize);
        value
    }
    pub(in crate::policy) fn pairs(self) -> impl Iterator<Item = (&'static str, usize)> {
        let calls = self.calls.iter().sum::<usize>();
        let totals = [("ming_tool_calls", calls), ("ming_tool_ns", self.elapsed)];
        (calls > 0)
            .then_some(totals.into_iter().chain(NAMES.into_iter().zip(self.calls)))
            .into_iter()
            .flatten()
    }
}
