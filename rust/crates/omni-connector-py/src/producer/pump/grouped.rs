// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! One borrowed snapshot per model request, one row per round, and at most
//! one encoded frame awaiting delivery. A committed prefix is irreversible:
//! a later tensor, build, codec or I/O failure ends only that generation.
//! The cohort's original materialization deadline covers all these rounds.

use super::*;
use crate::policy::Rows;

struct Cursor {
    epoch: Epoch,
    request: Py<Snapshot>,
    rows: Rows,
    perf: Option<(i64, i64)>,
}

impl Worker {
    fn start_rows(
        &mut self,
        py: Python<'_>,
        epoch: &Epoch,
        mut frame: Frame,
    ) -> PyResult<Option<Cursor>> {
        let Some(state) = self.states.get_mut(&epoch.id) else {
            return Ok(None);
        };
        if state.failed
            || state.request.omit
            || !state
                .history
                .accept(&mut frame.sampled, &state.request.stop, false)
        {
            return Ok(None);
        }
        let Some(output) = frame.output else {
            return Ok(None);
        };
        let policy = self.policy.as_mut().expect("grouped sender policy");
        // Validate the complete matrix shape before emitting even its first
        // packet. Row data stays in the snapshot until its turn arrives.
        let Some(rows) = policy.rows(output.bind(py))? else {
            return Ok(None);
        };
        let sampled = PyList::new(py, frame.sampled)?;
        let request = Py::new(py, state.snapshot(py, epoch, false, false, &sampled))?;
        Ok(Some(Cursor {
            epoch: epoch.clone(),
            request,
            rows,
            perf: frame.perf,
        }))
    }

    fn next_row(&mut self, py: Python<'_>, cursor: &mut Cursor) -> PyResult<Option<Packet>> {
        let state = self
            .states
            .get_mut(&cursor.epoch.id)
            .expect("registered grouped sender");
        let policy = self.policy.as_mut().expect("grouped sender policy");
        let row = cursor.rows.next(py)?;
        let Some(data) = policy.process(
            &row,
            cursor.request.bind(py).as_any(),
            false,
            state.index,
            None,
            crate::policy::Origin::Live {
                history: &state.history.ids,
                accepted: &[],
            },
        )?
        else {
            return Ok(None);
        };
        if let Some((a, b)) = cursor.perf.take() {
            full::group(&data, "meta")?.set_item("duplex_perf_chunk", vec![a, b])?;
        }
        state.packet(&cursor.epoch, data).map(Some)
    }

    fn reject_row(
        &mut self,
        py: Python<'_>,
        owner: &Producer,
        epoch: &Epoch,
        error: PyErr,
    ) -> PyResult<()> {
        if !error.is_instance_of::<pyo3::exceptions::PyException>(py)
            || error.is_instance_of::<pyo3::exceptions::PyMemoryError>(py)
        {
            return Err(error);
        }
        let client = self.states.get(&epoch.id).map_or(0, |s| s.request.client);
        self.fail_request(py, owner, epoch, client, error.to_string())
    }

    pub(super) fn grouped(
        &mut self,
        py: Python<'_>,
        owner: &Producer,
        epochs: Vec<Option<Epoch>>,
        batch: Batch,
        deadline: Duration,
    ) -> PyResult<()> {
        let mut ready = VecDeque::new();
        for (entry, frame) in epochs.into_iter().zip(batch.frames) {
            let Some(epoch) = entry else { continue };
            if !owner.is_live(py, &epoch) {
                continue;
            }
            match self.start_rows(py, &epoch, frame) {
                Ok(Some(cursor)) => ready.push_back(cursor),
                Ok(None) => {}
                Err(error) => self.reject_row(py, owner, &epoch, error)?,
            }
        }

        while let Some(mut cursor) = ready.pop_front() {
            let epoch = &cursor.epoch;
            if !owner.is_live(py, epoch) || self.states.get(&epoch.id).is_none_or(|s| s.failed) {
                continue;
            }
            if monotonic()? >= deadline {
                self.reject_row(
                    py,
                    owner,
                    epoch,
                    PyRuntimeError::new_err("grouped output expired before processing row"),
                )?;
                continue;
            }
            match self.next_row(py, &mut cursor) {
                Ok(Some(packet)) => {
                    // Finish the ordered send (including acknowledgement)
                    // before selecting another row for this stream. The
                    // codec's MAX_FRAME_BYTES also caps in-flight bytes.
                    self.deliver_at(
                        py,
                        owner,
                        Cohort {
                            packets: vec![packet],
                            done: vec![],
                        },
                        deadline,
                    )?;
                }
                Ok(None) if monotonic()? >= deadline => {
                    self.reject_row(
                        py,
                        owner,
                        &cursor.epoch,
                        PyRuntimeError::new_err("grouped output expired during row build"),
                    )?;
                    continue;
                }
                Ok(None) => {}
                Err(error) => {
                    self.reject_row(py, owner, &cursor.epoch, error)?;
                    continue;
                }
            }
            if cursor.rows.remaining() > 0 {
                ready.push_back(cursor);
            }
        }
        Ok(())
    }
}
