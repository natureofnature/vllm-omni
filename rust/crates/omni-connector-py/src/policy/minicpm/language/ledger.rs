// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! A hidden row belongs to the token fed to the model. Never match
//! against the logits it predicts. Cumulative and unit ledgers differ.

use super::*;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

static WARNED_LENGTH: AtomicBool = AtomicBool::new(false);

fn warn(py: Python<'_>, reason: &str) -> PyResult<()> {
    py.import("logging")?
        .call_method1("getLogger", ("vllm_omni.rust_full.minicpm",))?
        .call_method1("warning", (reason,))?;
    Ok(())
}

pub(super) struct Ledger<'py> {
    latent: Bound<'py, PyAny>,
    ids: Bound<'py, PyAny>,
    positions: Bound<'py, PyAny>,
}

impl<'py> Ledger<'py> {
    pub fn read(mm: &Bound<'py, PyAny>, output: &Bound<'py, PyAny>) -> PyResult<Option<Self>> {
        let mut latent = get(mm, "latent")?;
        if latent.is_none() {
            latent = attr(output, "hidden_states")?
        }
        if latent.is_none() {
            return Ok(None);
        }
        let mut latent = latent.call_method0("detach")?;
        if latent.getattr("ndim")?.extract::<usize>()? == 3 && rows(&latent)? == 1 {
            latent = latent.call_method1("squeeze", (0,))?;
        }
        Ok(Some(Self {
            latent,
            ids: get(mm, "latent_input_ids")?,
            positions: get(mm, "latent_positions")?,
        }))
    }

    pub fn empty(&self) -> PyResult<Bound<'py, PyAny>> {
        slice(&self.latent, 0, 0)
    }

    fn has_rows(&self, torch: Torch<'_, 'py>) -> PyResult<bool> {
        Ok(torch.is_tensor(&self.ids)? && torch.is_tensor(&self.positions)?)
    }

    fn tensors(&self) -> PyResult<(Vec<i64>, Vec<i64>)> {
        Ok((tokens::flat(&self.ids)?, tokens::flat(&self.positions)?))
    }

    /// Positional fallback exists only in non-streaming conversation mode.
    pub fn turn(
        &self,
        torch: Torch<'_, 'py>,
        all: &[i64],
        start: usize,
        end: usize,
    ) -> PyResult<Bound<'py, PyAny>> {
        let len = rows(&self.latent)?;
        let positional = || slice(&self.latent, start as isize, end as isize);
        let result = if !self.has_rows(torch)? {
            positional()?
        } else if numel(&self.ids)? != len || numel(&self.positions)? != len {
            if !WARNED_LENGTH.swap(true, Relaxed) {
                warn(
                    self.latent.py(),
                    "MiniCPM-o turn ledger length mismatch, using positional rows",
                )?
            }
            positional()?
        } else {
            let (ids, positions) = self.tensors()?;
            let mut latest = vec![None; end - start];
            for (row, pos) in positions.into_iter().enumerate() {
                let Ok(pos) = usize::try_from(pos) else {
                    continue;
                };
                if (start..end).contains(&pos) {
                    latest[pos - start] = Some(row)
                }
            }
            // Rejected speculative drafts and repeated forwards may occupy
            // the same position. Verify the newest row, never an older hit.
            let mut selected = Vec::new();
            for (offset, row) in latest.into_iter().enumerate() {
                let Some(row) = row.filter(|r| ids[*r] == all[start + offset]) else {
                    break;
                };
                selected.push(row);
            }
            if selected.len() + 1 < end - start {
                warn(
                    self.latent.py(),
                    "MiniCPM-o turn ledger is missing rows before the final token",
                )?
            }
            self.latent.get_item(selected)?
        };
        dense(&result)
    }

    pub fn unit(
        &self,
        torch: Torch<'_, 'py>,
        unit: &[i64],
        range: std::ops::Range<usize>,
        live: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        if !self.has_rows(torch)? {
            return Err(PyValueError::new_err("missing latent row ledger"));
        }
        let (ids, positions) = self.tensors()?;
        if ids.len() != rows(&self.latent)? || positions.len() != ids.len() {
            return Err(PyValueError::new_err("latent row ledger mismatch"));
        }
        if range.start >= range.end || range.end > unit.len() {
            return Err(PyValueError::new_err("invalid handoff slice"));
        }
        // A lookahead frame may have fed the final terminator. Scan both
        // legal widths and let the latest contiguous unit win.
        let base = [unit.len(), unit.len() - 1]
            .into_iter()
            .filter(|&width| width >= range.end && (!live || width == unit.len()))
            .filter_map(|width| {
                ids.windows(width)
                    .enumerate()
                    .rev()
                    .find_map(|(at, block)| {
                        if block != &unit[..width] {
                            return None;
                        }
                        positions[at..at + width]
                            .windows(2)
                            .all(|pair| pair[0].checked_add(1) == Some(pair[1]))
                            .then_some(at)
                    })
            })
            .max()
            .ok_or_else(|| {
                PyValueError::new_err(if live {
                    "MiniCPM-o Live: no latent rows for unit"
                } else {
                    "MiniCPM-o native duplex: missing own-token hidden states"
                })
            })?;
        let result = slice(
            &self.latent,
            (base + range.start) as isize,
            (base + range.end) as isize,
        )?;
        dense(&result)
    }
}

pub(super) fn dense<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    value.call_method0("float")?.call_method0("contiguous")
}
