// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Trim cumulative completions to the next unit and align spoken text
//! to the exact rows handed to the Talker.

use super::*;

pub(super) struct Unit {
    pub ids: Vec<i64>,
    pub text: String,
    pub start: bool,
}

pub(super) fn prepare(
    tx: &mut Transaction<'_>,
    index: usize,
    ids: Vec<i64>,
    mut text: String,
    special: &Special,
    aligned: bool,
) -> PyResult<Unit> {
    let tracked = tx.start(index)?;
    let previous = tx.cursor.as_ref();
    // A cumulative list may restart or shrink on interruption. Match its
    // prefix instead of advancing by a character count in decoded text.
    let sent = previous
        .filter(|p| ids.starts_with(&p.sent))
        .map_or(0, |prior| prior.sent.len());
    let start = sent == 0 || previous.is_none_or(|prior| prior.turn_id != tx.model_turn);
    let tokens = &ids[sent..];
    let spoken = if aligned {
        special.spoken(tokens)?
    } else {
        tokens
    };
    if spoken != tokens {
        text.clear()
    }
    let delta = spoken.to_vec();
    if tracked {
        if let Some(decoded) = decoder::decode(tx, &delta, Some(special), false)? {
            text = decoded
        } else if sent != 0 {
            text.clear();
            tx.context()
                .py()
                .import("logging")?
                .call_method1("getLogger", ("vllm_omni.rust_full.minicpm",))?
                .call_method1(
                    "warning",
                    ("MiniCPM-o duplex token decoder missing, suppressing cumulative text",),
                )?;
        }
        if let Some(cursor) = &mut tx.cursor {
            cursor.sent = ids.into();
            cursor.turn_id = tx.model_turn;
            if start {
                cursor.reset_turn()
            }
        }
    }
    Ok(Unit {
        ids: delta,
        text,
        start,
    })
}

pub(super) struct Speech<'py> {
    pub ids: Vec<i64>,
    pub hidden: Bound<'py, PyAny>,
    pub end: bool,
    pub segment: bool,
    pub flush: bool,
    pub restart: bool,
    pub sentence: bool,
}

fn first_unit(ids: &[i64], s: &Special) -> usize {
    let stop = |id| s.listen == Some(id) || s.chunk_end(id);
    let mut at = 0;
    while at + 1 < ids.len() {
        if stop(ids[at]) {
            at += 1;
            continue;
        }
        if s.delegate == Some(ids[at]) {
            if let Some(end) = ids[at + 1..].iter().position(|&id| stop(id)) {
                let next = at + end + 2;
                if next < ids.len() {
                    at = next;
                    continue;
                }
            }
        }
        break;
    }
    at
}

impl<'py> Speech<'py> {
    pub fn select(
        torch: Torch<'_, 'py>,
        unit: &mut Unit,
        prompt: &[i64],
        mm: &Bound<'py, PyAny>,
        ledger: &Ledger<'py>,
        special: &Special,
        aligned: bool,
    ) -> PyResult<Option<(Self, Option<i64>)>> {
        let bos=special.bos.ok_or_else(||PyValueError::new_err("MiniCPM-o native duplex TTS handoff requires tokenizer-derived <|tts_bos|> metadata"))?;
        let ids = &unit.ids;
        let first = first_unit(ids, special);
        let mut decision = None;
        let start = if first == 0 && prompt.last() == Some(&bos) {
            0
        } else if let Some(&id) = ids.get(first) {
            if !special.boundary(id, aligned) {
                if special.delegation() && [special.open, special.close].contains(&Some(id)) {
                    decision = Some(id)
                }
                first + 1
            } else if special.chunk_end(id) {
                first
            } else {
                return Ok(None);
            }
        } else {
            return Ok(None);
        };
        let stop = ids[start..]
            .iter()
            .position(|&id| special.boundary(id, aligned))
            .map_or(ids.len(), |i| i + start);
        let segment = ids.get(stop).is_some_and(|&id| special.chunk_end(id));
        let hidden = if stop > start {
            ledger.unit(torch, &ids[first..], start - first..stop - first, false)?
        } else if segment {
            if !special.delegation() {
                unit.text.clear()
            }
            ledger.empty()?
        } else {
            return Ok(None);
        };
        let spoken = ids[start..stop].to_vec();
        let end = !spoken.is_empty()
            && (spoken.last().copied() == special.turn_end
                || (ids.last().copied() == special.listen
                    && metadata::scalar(&get(mm, "duplex_speech_yield")?)? == Some(1)));
        Ok(Some((
            Self {
                ids: spoken,
                hidden,
                end,
                segment,
                flush: false,
                restart: false,
                sentence: false,
            },
            decision,
        )))
    }

    pub fn finalize(
        &mut self,
        tx: &mut Transaction<'py>,
        unit: &mut Unit,
        special: &Special,
        decision: Option<i64>,
        aligned: bool,
    ) -> PyResult<()> {
        let mut spoken = None;
        if !self.ids.is_empty() {
            spoken = decoder::decode(tx, &self.ids, Some(special), aligned)?;
            if !special.delegation() {
                if let Some(text) = &spoken {
                    unit.text.clone_from(text)
                }
            }
        }
        if tx.cursor.is_some() {
            let control_len = self.ids.len() + usize::from(decision.is_some());
            // A decision may change mute state without contributing its
            // hidden row. The text channel must retain the literal tags.
            if let (Some(open), Some(close)) = (special.open, special.close) {
                let state = &mut tx.cursor.as_mut().ok_or_else(missing)?.delegate;
                let mut keep = Vec::new();
                let mut closed = false;
                for (index, id) in decision
                    .into_iter()
                    .chain(self.ids.iter().copied())
                    .enumerate()
                {
                    if id == open {
                        state.muted = true
                    } else if id == close {
                        state.muted = false
                    } else if !state.muted {
                        keep.push(index - usize::from(decision.is_some()))
                    }
                    closed |= Some(id) == special.turn_end;
                }
                if closed {
                    state.muted = false
                }
                let changed = keep.len() != self.ids.len();
                if changed {
                    self.ids = keep.iter().map(|&i| self.ids[i]).collect();
                    self.hidden = self.hidden.get_item(keep)?;
                }
                if changed || decision.is_some() {
                    spoken = decoder::decode(tx, &self.ids, None, false)?
                }
            }
            let state = tx.cursor.as_mut().ok_or_else(missing)?;
            if special.open.is_some() {
                let flags = &mut state.delegate;
                let silent = control_len != 0 && self.ids.is_empty();
                let bare =
                    !self.ids.is_empty() && self.ids.iter().all(|&id| Some(id) == special.turn_end);
                self.flush = silent && flags.active;
                let skip = silent || (flags.flushed && bare);
                self.restart = !flags.active && !skip && !self.ids.is_empty();
                if self.flush {
                    flags.active = false;
                    flags.flushed = true;
                } else if self.restart {
                    flags.flushed = false
                }
                if skip {
                    self.ids.clear();
                    self.hidden = slice(&self.hidden, 0, 0)?;
                } else if !self.ids.is_empty() {
                    flags.active = true
                }
            }
            if let Some(text) = spoken {
                state.tail.push_str(&text);
                if let Some((cut, _)) = state.tail.char_indices().rev().nth(15) {
                    state.tail.drain(..cut);
                }
            }
            self.sentence = self.end && decoder::sentence(&state.tail);
        }
        Ok(())
    }
}

pub(super) fn missing() -> PyErr {
    PyValueError::new_err("native duplex Talker handoff is missing request-local streaming state")
}
