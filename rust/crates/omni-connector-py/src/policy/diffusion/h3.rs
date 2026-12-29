// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! MiniMax H3 encoder layout, v2. Validate the packed slots in place.
//! Splitting every tensor and concatenating the same rows again would
//! double host traffic for requests carrying references and edit masks.

use super::*;
use crate::policy::ops::{cpu, Torch};

const LAYOUT: &str = "minimax_h3_encoder_layout";
const TEXT: &str = "minimax_h3.text_conditioning/v1";

fn checked(n: Option<usize>) -> PyResult<usize> {
    n.ok_or_else(|| bad("MiniMax H3 encoder layout size overflow"))
}

struct Slot {
    name: &'static str,
    width: usize,
    rows: usize,
    edits: usize,
    mask: usize,
}

impl Slot {
    fn packed<'py>(
        &self,
        torch: Torch<'_, 'py>,
        data: Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let rows = checked(
            checked(self.rows.checked_add(self.edits))?.checked_add(self.mask.div_ceil(self.width)),
        )?;
        let shape = data.getattr("shape")?.extract::<Vec<usize>>()?;
        let fp32 = torch.0.getattr("float32")?;
        let valid = if rows == 0 {
            shape == [0]
        } else {
            shape == [rows, self.width]
        };
        if !valid || !data.getattr("dtype")?.is(&fp32) {
            let expected = if rows == 0 {
                "[0]".to_owned()
            } else {
                format!("[{rows}, {}]", self.width)
            };
            return Err(bad(format!(
                "MiniMax H3 packed {} condition must be FP32 with shape {expected}",
                self.name
            )));
        }
        if rows == 0 {
            let kw = PyDict::new(data.py());
            kw.set_item("dtype", fp32)?;
            return torch.0.call_method("empty", ((0,),), Some(&kw));
        }
        let result = data.call_method0("contiguous")?;
        if self.edits == 0 {
            return Ok(result);
        }
        // Repacking an edit always owns a new tensor. Mask padding must
        // be zero even when the source buffer carried stale tail bytes.
        let result = result.call_method0("clone")?;
        let tail = self.mask % self.width;
        if tail != 0 {
            result
                .get_item(-1)?
                .call_method1("narrow", (0, tail, self.width - tail))?
                .call_method0("zero_")?;
        }
        Ok(result)
    }
}

fn slots(values: &[i64]) -> PyResult<[Slot; 2]> {
    if values.len() < 2 {
        return Err(bad("MiniMax H3 encoder layout header is truncated"));
    }
    if values[..2] != [1, 2] {
        return Err(bad(format!(
            "unsupported MiniMax H3 encoder wire schema {}:{}",
            values[0], values[1]
        )));
    }
    if values.len() < 15 {
        return Err(bad("MiniMax H3 encoder layout header is truncated"));
    }
    if !(1..=3).contains(&values[2]) {
        return Err(bad("unsupported MiniMax H3 wire task code"));
    }
    if values[3..8].iter().any(|&v| v <= 0) {
        return Err(bad("MiniMax H3 encoder wire dimensions must be positive"));
    }
    if values[8..15].iter().any(|&v| v < 0) {
        return Err(bad("MiniMax H3 encoder layout counts must be non-negative"));
    }
    let h = values[3] as usize;
    let w = values[4] as usize;
    let t = values[6] as usize;
    let audio_t = values[7] as usize;
    let visual_end = checked(15usize.checked_add(checked((values[8] as usize).checked_mul(3))?))?;
    let audio_end = checked(visual_end.checked_add(values[9] as usize))?;
    let refs_end = checked(audio_end.checked_add(checked((values[10] as usize).checked_mul(5))?))?;
    if checked(refs_end.checked_add(values[11] as usize))? != values.len() {
        return Err(bad(
            "MiniMax H3 encoder layout size does not match the header",
        ));
    }
    let mut visual_rows = 0usize;
    for shape in values[15..visual_end].chunks(3) {
        if shape.iter().any(|&v| v <= 0) || shape[1] % 2 != 0 || shape[2] % 2 != 0 {
            return Err(bad("MiniMax H3 visual condition shapes must be positive [T, H, W] triplets with even H/W"));
        }
        let rows = checked(
            (shape[0] as usize)
                .checked_mul(shape[1] as usize / 2)
                .and_then(|v| v.checked_mul(shape[2] as usize / 2)),
        )?;
        visual_rows = checked(visual_rows.checked_add(rows))?;
    }
    let mut audio_rows = 0usize;
    for &length in &values[visual_end..audio_end] {
        if length <= 0 {
            return Err(bad("MiniMax H3 audio condition lengths must be positive"));
        }
        audio_rows = checked(audio_rows.checked_add(checked((length as usize).checked_mul(2))?))?;
    }
    if values[audio_end..refs_end]
        .chunks(5)
        .any(|r| !(1..=4).contains(&r[0]))
    {
        return Err(bad("unsupported MiniMax H3 ref kind code"));
    }
    let video_edit = values[12] as usize;
    let audio_edit = values[13] as usize;
    let audio_source = values[14] as usize;
    let mut video_mask = 0;
    if video_edit > 0 {
        let volume = |stride: usize| {
            checked(
                t.checked_mul(h / stride)
                    .and_then(|n| n.checked_mul(w / stride)),
            )
        };
        if volume(32)? != video_edit {
            return Err(bad("MiniMax H3 video edit rows are inconsistent"));
        }
        video_mask = volume(16)?;
    }
    if audio_edit > 0 && audio_edit != checked(audio_t.checked_mul(2))? {
        return Err(bad("MiniMax H3 audio edit rows are inconsistent"));
    }
    if (audio_edit == 0) != (audio_source == 0) || audio_source > audio_t {
        return Err(bad(
            "MiniMax H3 encoder audio edit source length is inconsistent",
        ));
    }
    Ok([
        Slot {
            name: "visual",
            width: 96,
            rows: visual_rows,
            edits: video_edit,
            mask: video_mask,
        },
        Slot {
            name: "audio",
            width: 32,
            rows: audio_rows,
            edits: audio_edit,
            mask: audio_edit,
        },
    ])
}

fn contiguous(torch: Torch<'_, '_>, v: &Bound<'_, PyAny>, name: &str) -> PyResult<()> {
    if !v.getattr("layout")?.is(&torch.0.getattr("strided")?)
        || !v.call_method0("is_contiguous")?.is_truthy()?
    {
        return Err(bad(format!(
            "{TEXT}: {name} must use contiguous strided layout"
        )));
    }
    Ok(())
}

fn text<'py>(
    torch: Torch<'_, 'py>,
    hidden: &Bound<'py, PyAny>,
    mut tags: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let shape = hidden.getattr("shape")?.extract::<Vec<usize>>()?;
    if shape.len() != 2 || shape[1] != 5120 {
        return Err(bad(format!(
            "{TEXT}: hidden_states must have shape [tokens, 5120]"
        )));
    }
    if !hidden.getattr("dtype")?.is(&torch.0.getattr("bfloat16")?) {
        return Err(bad(format!(
            "{TEXT}: hidden_states must have dtype torch.bfloat16"
        )));
    }
    contiguous(torch, hidden, "hidden_states")?;
    let dims = tags.getattr("shape")?.extract::<Vec<usize>>()?;
    if dims == [shape[0], 1] {
        tags = tags.call_method1("squeeze", (-1,))?;
    } else if dims != [shape[0]] {
        return Err(bad(format!(
            "{TEXT}: token_tags must align with hidden_states"
        )));
    }
    if !tags.getattr("dtype")?.is(&torch.0.getattr("int64")?) {
        return Err(bad(format!(
            "{TEXT}: token_tags must have dtype torch.int64"
        )));
    }
    contiguous(torch, &tags, "token_tags")?;
    if !tags
        .call_method1("ge", (0,))?
        .call_method1("logical_and", (tags.call_method1("le", (1,))?,))?
        .call_method0("all")?
        .is_truthy()?
    {
        return Err(bad(format!(
            "{TEXT}: text-encoder token_tags must contain only 0 and 1"
        )));
    }
    Ok(tags)
}

// Runner rows use dotted keys. Inline conditioning can use a nested
// dictionary or an OmniPayloadStruct with the same field names.
fn read<'py>(
    payload: &Bound<'py, PyAny>,
    section: &str,
    name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    if payload.hasattr("get")? {
        return ops::get(&ops::get(payload, section)?, name);
    }
    let group = attr(payload, section)?;
    if group.hasattr("get")? {
        ops::get(&group, name)
    } else {
        attr(&group, name)
    }
}

pub(super) fn normalize<'py>(payload: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    let py = payload.py();
    let normalized;
    let payload = if payload.hasattr("keys")? {
        let as_dict;
        let dict = if let Ok(mapping) = payload.cast::<PyDict>() {
            mapping
        } else {
            as_dict = py
                .get_type::<PyDict>()
                .call1((payload,))?
                .cast_into::<PyDict>()?;
            &as_dict
        };
        normalized = ops::unflatten(dict)?;
        normalized.as_any()
    } else {
        payload
    };
    let torch = Torch(&py.import("torch")?);
    let hidden = read(payload, "hidden_states", "output")?;
    let tags = read(payload, "meta", "token_role_ids")?;
    let visual = read(payload, "embed", "embedding")?;
    let audio = read(payload, "embed", "speech_feat")?;
    for item in [&hidden, &tags, &visual, &audio] {
        if !torch.is_tensor(item)? {
            return Err(bad(
                "MiniMax H3 encoder wire requires text, visual and audio tensors",
            ));
        }
    }
    let tags = text(torch, &hidden, tags)?;
    let layout = read(payload, "kv_metadata", LAYOUT)?;
    if !torch.is_tensor(&layout)? {
        return Err(bad(
            "MiniMax H3 wire payload requires one packed encoder layout tensor",
        ));
    }
    let dtype = layout.getattr("dtype")?;
    let mut integer = false;
    for key in ["uint8", "int8", "int16", "int32", "int64"] {
        integer |= dtype.is(&torch.0.getattr(key)?);
    }
    if !integer || layout.getattr("ndim")?.extract::<usize>()? != 1 {
        return Err(bad(
            "MiniMax H3 encoder layout must be a one-dimensional integer tensor",
        ));
    }
    let values = cpu(&layout)?
        .call_method0("tolist")?
        .extract::<Vec<i64>>()?;
    let [video, sound] = slots(&values)?;
    let result = PyDict::new(py);
    let section = |name: &str| -> PyResult<Bound<'py, PyDict>> {
        let group = PyDict::new(py);
        result.set_item(name, &group)?;
        Ok(group)
    };
    section("hidden_states")?.set_item("output", hidden)?;
    section("meta")?.set_item("token_role_ids", tags)?;
    let embed = section("embed")?;
    embed.set_item("embedding", video.packed(torch, visual)?)?;
    embed.set_item("speech_feat", sound.packed(torch, audio)?)?;
    let kw = PyDict::new(py);
    kw.set_item("dtype", torch.0.getattr("int64")?)?;
    section("kv_metadata")?
        .set_item(LAYOUT, torch.0.call_method("tensor", (values,), Some(&kw))?)?;
    let base = ops::get(payload, "base_hidden_states")?;
    let roles = ops::get(payload, "base_token_tags")?;
    if torch.is_tensor(&base)? && torch.is_tensor(&roles)? {
        result.set_item("base_hidden_states", base)?;
        result.set_item("base_token_tags", roles)?;
    }
    Ok(result)
}
