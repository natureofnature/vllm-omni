// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Code2Wav's cache metadata uses a per-turn counter. Wire numbering
//! belongs solely to Producer, including empty replacement snapshots.

use super::*;
use metadata::{scalar, section, Turn};

pub(super) const SILENCE: i64 = 4218;

pub(super) fn envelope<'py>(wire: &str, meta: &Bound<'py, PyDict>) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(meta.py());
    meta.set_item("replace_runtime_additional_information", true)?;
    out.set_item("meta", meta)?;
    out.set_item("request_id", wire)?;
    Ok(out)
}

pub(super) struct Packet {
    pub values: Vec<i64>,
    pub count: usize,
    pub left: usize,
    pub seq: usize,
    pub epoch: usize,
    pub last: bool,
    pub turn: Turn,
}

impl Packet {
    pub fn render<'py>(
        self,
        torch: Torch<'_, 'py>,
        step: &Step<'_, 'py>,
        wire: &str,
        meta: &Bound<'py, PyDict>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let out = envelope(wire, meta)?;
        let py = out.py();
        let codes = PyDict::new(py);
        let options = PyDict::new(py);
        options.set_item("dtype", torch.0.getattr("long")?)?;
        codes.set_item(
            "audio",
            torch
                .0
                .call_method("tensor", (self.values,), Some(&options))?,
        )?;
        if self.seq == 0 && self.epoch == 0 {
            let data = section(step.request, "codes")?;
            let info = section(step.request, "meta")?;
            let reference = audio::unpack(torch, get(&data, "ref")?)?;
            if !reference.is_none() {
                let wave = audio::float(torch, &reference)?
                    .call_method1("reshape", (-1,))?
                    .call_method0("cpu")?;
                codes.set_item("ref", wave)?;
            }
            if let Some(rate) = scalar(&get(&info, "ref_audio_sr")?)? {
                meta.set_item("ref_audio_sr", rate)?
            }
        }
        out.set_item("codes", codes)?;
        meta.set_item("request_id", wire)?;
        meta.set_item("req_id", vec![wire])?;
        meta.set_item("chunk_seq", self.seq)?;
        meta.set_item("cache_epoch", self.epoch)?;
        meta.set_item("codec_chunk_frames", self.count)?;
        meta.set_item("codec_left_context_frames", self.left)?;
        meta.set_item("left_context_size", self.left)?;
        meta.set_item("code_flat_numel", self.count + self.left)?;
        meta.set_item("last_chunk", self.last)?;
        let finished = torch.flag(self.last)?;
        meta.set_item("stream_finished", &finished)?;
        if !meta.contains("finished")? {
            meta.set_item("finished", &finished)?
        }
        if let Some(epoch) = self.turn.0 {
            meta.set_item("duplex_epoch", epoch)?
        }
        if let Some(turn) = self.turn.1 {
            meta.set_item("duplex_turn_id", turn)?
        }
        Ok(out)
    }
}

pub(super) fn full<'py>(
    torch: Torch<'_, 'py>,
    step: &Step<'_, 'py>,
    wire: &str,
    left: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let delta = delta::read(torch, step.output, wire)?;
    let count = delta.len();
    let left = if count == 0 { 0 } else { left };
    let mut values = vec![SILENCE; left];
    values.extend(delta);
    let info = section(step.request, "meta")?;
    let duplex = section(step.request, "duplex")?;
    let turn = if duplex.contains("model_turn_id")? {
        "model_turn_id"
    } else {
        "turn_id"
    };
    let turn = (
        scalar(&get(&duplex, "epoch")?)?,
        scalar(&get(&duplex, turn)?)?,
    );
    let meta = PyDict::new(step.output.py());
    let text = get(&info, "native_duplex_segment_text")?;
    if text.is_instance_of::<PyString>() {
        meta.set_item("native_duplex_segment_text", text)?
    }
    for key in ["segment_end", "turn_end"] {
        meta.set_item(key, get(&info, key)?.is_truthy()?)?
    }
    meta.set_item("tts_is_last_chunk", true)?;
    Packet {
        values,
        count,
        left,
        seq: 0,
        epoch: 0,
        last: true,
        turn,
    }
    .render(torch, step, wire, &meta)
}
