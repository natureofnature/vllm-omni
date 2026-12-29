// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Streaming audio retains only the overlap and the unsent suffix. The
//! absolute frame frontier is independent of ramp and backlog width changes.
use super::*;
use std::collections::VecDeque;

#[derive(Default)]
pub(super) struct Window {
    frames: VecDeque<Py<PyAny>>,
    retained: usize,
    pub sent: usize,
    pub sequence: usize,
    pub closed: bool,
}

impl Window {
    pub fn pending(&self) -> usize {
        self.frames.len() - self.retained
    }

    pub fn total(&self) -> usize {
        self.sent + self.pending()
    }

    pub fn push(&mut self, frame: Bound<'_, PyAny>) {
        self.frames.push_back(frame.unbind());
    }

    pub fn extend(&mut self, frames: &Bound<'_, PyAny>) -> PyResult<()> {
        for row in frames.call_method1("unbind", (0,))?.try_iter()? {
            self.push(row?);
        }
        Ok(())
    }

    /// All frames are 1-D CPU tensors. Stack directly on the desired axis
    /// to preserve contiguous strides even for single-frame DAC windows.
    pub fn stack<'py>(
        &self,
        torch: Torch<'_, 'py>,
        left: usize,
        count: usize,
        time_major: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.stack_range(
            torch,
            self.retained - left..self.retained + count,
            time_major,
        )
    }

    pub fn tail<'py>(&self, torch: Torch<'_, 'py>, count: usize) -> PyResult<Bound<'py, PyAny>> {
        self.stack_range(torch, self.frames.len() - count..self.frames.len(), true)
    }

    fn stack_range<'py>(
        &self,
        torch: Torch<'_, 'py>,
        range: std::ops::Range<usize>,
        time_major: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = torch.0.py();
        let rows = PyList::new(py, self.frames.range(range).map(|frame| frame.bind(py)))?;
        torch
            .0
            .call_method1("stack", (rows, usize::from(!time_major)))
    }

    pub fn advance(&mut self, count: usize, overlap: usize, closed: bool) {
        let consumed = self.retained + count;
        self.sent += count;
        self.sequence += 1;
        self.closed = closed;
        if closed {
            self.frames.clear();
            self.retained = 0;
        } else {
            self.retained = consumed.min(overlap);
            self.frames.drain(..consumed - self.retained);
        }
    }
}
