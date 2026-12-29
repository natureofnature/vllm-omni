// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! A grouped producer never creates a Python tuple or list of pending
//! packets. Only the direct replay ABI gathers outputs to compare to the
//! original processor's return value.

use super::*;
use pyo3::types::PyTuple;

pub(crate) struct Rows {
    tensor: Py<PyAny>,
    index: usize,
    len: usize,
}

impl Rows {
    pub(crate) fn remaining(&self) -> usize {
        self.len - self.index
    }

    pub(crate) fn next<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let row = self.tensor.bind(py).get_item(self.index)?;
        self.index += 1;
        Ok(row)
    }
}

impl Compiled {
    pub(crate) fn grouped(&self) -> bool {
        self.policy.row_width().is_some()
    }

    pub(crate) fn rows(&mut self, output: &Bound<'_, PyAny>) -> PyResult<Option<Rows>> {
        let width = self
            .policy
            .row_width()
            .ok_or_else(|| PyValueError::new_err("processor is not grouped"))?;
        let py = output.py();
        let result = (|| {
            let audio = ops::field(output, "codes", "audio")?;
            if !ops::Torch(&py.import("torch")?).is_tensor(&audio)? || ops::numel(&audio)? == 0 {
                return Ok(None);
            }
            let shape = audio.getattr("shape")?.extract::<Vec<usize>>()?;
            let (tensor, len) = match shape.as_slice() {
                [q] if *q == width => (audio.call_method1("unsqueeze", (0,))?, 1),
                [count, q] if *q == width => (audio, *count),
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "expected [N, {width}] audio matrix, got {shape:?}"
                    )))
                }
            };
            Ok(Some(Rows {
                tensor: tensor.unbind(),
                len,
                index: 0,
            }))
        })();
        if result.is_err() {
            self.counts.calls += 1;
        }
        result
    }

    pub(super) fn replay_rows<'py>(
        &mut self,
        output: &Bound<'py, PyAny>,
        request: &Bound<'py, PyAny>,
        finished: bool,
        index: usize,
        observed_at: Option<f64>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let py = output.py();
        let finished = finished
            || (request.hasattr("is_finished")?
                && request.call_method0("is_finished")?.is_truthy()?);
        let Some(mut rows) = self.rows(output)? else {
            return self
                .process(
                    py.None().bind(py),
                    request,
                    finished,
                    index,
                    None,
                    Origin::Replay(observed_at),
                )
                .map(|p| p.map(Bound::into_any));
        };
        let mut packets = Vec::new();
        while rows.remaining() > 0 {
            let row = rows.next(py)?;
            if let Some(packet) = self.process(
                &row,
                request,
                finished && rows.remaining() == 0,
                index.saturating_add(packets.len()),
                None,
                Origin::Replay(observed_at),
            )? {
                packets.push(packet);
            }
        }
        Ok(match packets.len() {
            0 => None,
            1 => packets.pop().map(Bound::into_any),
            _ => Some(PyTuple::new(py, packets)?.into_any()),
        })
    }
}
