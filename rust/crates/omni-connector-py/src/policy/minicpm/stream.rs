// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Resumable codec state. One owner may span multiple turns and each
//! turn may include several speech flushes. Never reuse a retired owner.

use super::*;
use metadata::{Condition, Segment, Turn};
use packet::{Packet, SILENCE};

#[derive(Clone, Default)]
struct Window {
    pending: Vec<i64>,
    text: Vec<u8>,
    recorded: bool,
    overlap: Vec<i64>,
    started: bool,
    partial: bool,
}

impl Window {
    fn take(&mut self, mode: &Mode, segment: &Segment<'_>) -> Option<(Vec<i64>, usize, usize)> {
        let width = if self.started { mode.chunk } else { mode.first };
        let left = if mode.aligned { 0 } else { mode.left };
        if !segment.flush {
            if self.pending.len() < width {
                return None;
            }
            // MiniCPM-o 5.5 permits one early cut per duplex unit. 26 is
            // the model's MINICPMO45_DUPLEX_CODEC_TOKENS_PER_CHUNK.
            if mode.aligned {
                if self.partial || !segment.native || segment.live || !(13..25).contains(&width) {
                    return None;
                }
                self.partial = true;
            }
        } else {
            self.partial = false
        }
        let last = segment.closes();
        let count = if !segment.flush {
            width
        } else if !mode.aligned && segment.native && !last && self.pending.len() < 5 {
            0
        } else {
            self.pending.len()
        };
        let mut values = if count > 0 && !self.started {
            vec![SILENCE; left]
        } else if count > 0 || last {
            self.overlap.clone()
        } else {
            Vec::new()
        };
        let context = values.len();
        if count > 0 {
            values.extend(self.pending.drain(..count));
            self.overlap = values[values.len() - left..].to_vec();
            self.started = true;
        }
        Some((values, count, context))
    }

    fn append_text(&mut self, segment: &Segment<'_>) -> PyResult<()> {
        if segment.native && !self.recorded {
            if let Some(text) = &segment.text {
                let bytes = cpu(text)?
                    .call_method0("byte")?
                    .call_method1("reshape", (-1,))?
                    .call_method0("tolist")?
                    .extract::<Vec<u8>>()?;
                if !bytes.is_empty() {
                    self.text.extend(bytes);
                    self.recorded = true;
                }
            }
        }
        Ok(())
    }

    fn emit_text<'py>(
        &mut self,
        torch: Torch<'_, 'py>,
        segment: &Segment<'py>,
        aligned: bool,
        audio: bool,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        if segment.native {
            if segment.flush {
                self.recorded = false
            }
            if audio || (aligned && segment.closes()) || (segment.text_only && segment.flush) {
                let py = torch.0.py();
                let kw = PyDict::new(py);
                kw.set_item("dtype", torch.0.getattr("uint8")?)?;
                let text = PyList::new(py, &self.text)?;
                self.text.clear();
                return torch.0.call_method("tensor", (text,), Some(&kw)).map(Some);
            }
            if aligned {
                return Ok(None);
            }
        }
        Ok(segment.text.clone())
    }
}

#[derive(Clone, Default)]
pub(super) struct Stream {
    owner: String,
    retired: HashSet<String>,
    epoch: usize,
    seq: usize,
    turn: Option<(i64, i64)>,
    closed: Option<Condition>,
    terminal_turn: Option<Turn>,
    window: Window,
}

impl Stream {
    pub fn new(owner: &str) -> Self {
        Self {
            owner: owner.to_owned(),
            ..Default::default()
        }
    }

    fn advance(&mut self) {
        self.epoch += 1;
        self.seq = 0;
        self.window = Window::default();
    }

    fn accepts(&mut self, owner: &str, request: &Bound<'_, PyAny>) -> PyResult<bool> {
        if self.retired.contains(owner) {
            return Ok(false);
        }
        if self.owner != owner {
            self.retired
                .insert(std::mem::replace(&mut self.owner, owner.to_owned()));
            self.advance();
            self.turn = None;
            self.closed = None;
            self.terminal_turn = None;
        }
        if metadata::aborted(request)? {
            self.retired.insert(owner.to_owned());
            self.window = Window::default();
            return Ok(false);
        }
        Ok(true)
    }

    fn accepts_turn(&mut self, segment: &Segment<'_>) -> bool {
        if let Some(turn) = segment.turn_key() {
            if let Some(prior) = self.turn {
                if turn < prior {
                    return false;
                }
                // A replacement turn may arrive without an explicit end
                // for the previous one. Discard even never-emitted text.
                if turn != prior {
                    if self.seq == 0 {
                        self.window = Window::default()
                    } else {
                        self.advance()
                    }
                }
            }
            self.turn = Some(turn);
        }
        match (self.closed, segment.condition_key()) {
            (Some(old), Some(next)) => next > old,
            _ => true,
        }
    }

    pub fn build<'py>(
        &mut self,
        torch: Torch<'_, 'py>,
        mode: &Mode,
        step: &Step<'_, 'py>,
        wire: &str,
        owner: &str,
    ) -> PyResult<Payload<'py>> {
        if !self.accepts(owner, step.request)? {
            return Ok(None);
        }
        let segment = Segment::read(torch, step)?;
        if !self.accepts_turn(&segment) {
            return Ok(None);
        }
        let meta = PyDict::new(step.output.py());
        if segment.native && segment.turn_end && self.terminal_turn == Some(segment.turn) {
            meta.set_item("is_segment_finished", torch.flag(true)?)?;
            return packet::envelope(wire, &meta).map(Some);
        }
        self.window
            .pending
            .extend(delta::read(torch, step.output, wire)?);
        self.window.append_text(&segment)?;
        if segment.flush {
            if let Some(condition) = segment.condition_key() {
                self.closed = Some(condition)
            }
        }
        let Some((mut values, count, left)) = self.window.take(mode, &segment) else {
            return Ok(None);
        };
        let last = segment.closes();
        if let Some(text) =
            self.window
                .emit_text(torch, &segment, mode.aligned, !values.is_empty())?
        {
            meta.set_item("llm_output_text_utf8", text)?;
        }
        if segment.flush && values.is_empty() && (!last || (segment.native && !segment.terminal)) {
            // A schedulable control row. code_flat_numel excludes the
            // placeholder, so the model cannot replay it as real audio.
            values.push(0)
        }
        let end = if segment.live {
            segment.live_end
        } else {
            segment.turn_end
        };
        meta.set_item("turn_end", end && last)?;
        meta.set_item("text_without_audio", segment.text_only)?;
        meta.set_item("tts_is_last_chunk", segment.flush)?;
        meta.set_item("is_segment_finished", torch.flag(last)?)?;
        if segment.native {
            meta.set_item("finished", torch.flag(segment.terminal)?)?
        }
        let packet = Packet {
            values,
            count,
            left,
            last,
            seq: self.seq,
            epoch: self.epoch,
            turn: segment.turn,
        };
        let out = packet.render(torch, step, wire, &meta)?;
        self.seq += 1;
        if last {
            if segment.native || segment.live {
                if segment.native && segment.turn_end {
                    self.terminal_turn = Some(segment.turn)
                }
                self.advance();
            } else {
                self.retired.insert(owner.to_owned());
                self.window = Window::default();
            }
        }
        Ok(Some(out))
    }
}
