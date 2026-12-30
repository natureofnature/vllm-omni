// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Keep the language and TTS token ledgers separate. Only packed CPU
//! float32 rows travel through the untyped intermediate-buffer wire.

use super::*;

pub(super) fn prompt<'py>(
    buffer: &Bound<'py, PyDict>,
    ids: &[i64],
    media: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let row = PyDict::new(buffer.py());
    row.set_item("prompt_token_ids", ids)?;
    row.set_item("model_intermediate_buffer", buffer)?;
    row.set_item("multi_modal_data", media)?;
    row.set_item("mm_processor_kwargs", buffer.py().None())?;
    Ok(row)
}

pub(super) fn buffer<'py>(
    py: Python<'py>,
    id: &str,
    prompt: &[i64],
    ids: &[i64],
    text: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let buffer = PyDict::new(py);
    let group = group(&buffer, "ids")?;
    let before = PyList::new(py, prompt)?;
    let after = PyList::new(py, ids)?;
    buffer.set_item("global_request_id", vec![id])?;
    buffer.set_item("prompt_token_ids", &before)?;
    buffer.set_item("llm_output_token_ids", &after)?;
    buffer.set_item("llm_output_text", vec![text])?;
    group.set_item("prompt", before)?;
    group.set_item("output", after)?;
    Ok(buffer)
}

fn condition<'py>(
    buffer: &Bound<'py, PyDict>,
    tokens: &[i64],
    hidden: &Bound<'py, PyAny>,
    suffix: usize,
) -> PyResult<Vec<i64>> {
    let len = tokens.len().max(rows(hidden)?) + suffix;
    group(buffer, "ids")?.set_item("tts", tokens)?;
    group(buffer, "hidden_states")?.set_item("tts", audio::pack_minicpm_handoff(hidden)?)?;
    group(buffer, "meta")?.set_item("next_stage_prompt_len", len)?;
    Ok(vec![0; len])
}

pub(super) fn turn<'py>(
    torch: Torch<'_, 'py>,
    buffer: &Bound<'py, PyDict>,
    prompt: &[i64],
    ids: &[i64],
    special: &Special,
    ledger: &Ledger<'py>,
    aligned: bool,
) -> PyResult<Vec<i64>> {
    let all = [prompt, ids].concat();
    let (bos, stops) = if aligned {
        (248100, [248101, 248046])
    } else {
        (151703, [151704, 151645])
    };
    let bos = special.bos.unwrap_or(bos);
    let lower = prompt.len().saturating_sub(1);
    let start = all[lower..]
        .iter()
        .rposition(|&id| id == bos)
        .map(|i| lower + i + 1)
        .or((!ids.is_empty()).then_some(prompt.len()));
    let Some(start) = start else {
        return prompt.last().map(|&id| vec![id]).ok_or_else(|| {
            PyValueError::new_err(
                "MiniCPM-o TTS stage requires at least one scheduler prompt token",
            )
        });
    };
    let end = all[start..]
        .iter()
        .position(|&id| {
            special.boundary(id, false) || (special.bos.is_none() && stops.contains(&id))
        })
        .map_or(all.len(), |i| start + i);
    let hidden = ledger.turn(torch, &all, start, end)?;
    let tokens = &all[start..start + rows(&hidden)?];
    group(buffer, "meta")?.set_item("replace_streaming_prompt", true)?;
    condition(buffer, tokens, &hidden, 2)
}

fn data_plane<'py>(tx: &Transaction<'py>, buffer: &Bound<'py, PyDict>) -> PyResult<()> {
    let owner = tx.duplex();
    if !owner.is_instance_of::<PyDict>() {
        return Ok(());
    }
    let duplex = group(buffer, "duplex")?;
    duplex.set_item("data_plane", true)?;
    let session = get(owner, "session_id")?;
    if session.is_instance_of::<PyString>() && !session.is_empty()? {
        duplex.set_item("session_id", session)?
    }
    let epoch = get(owner, "epoch")?;
    if epoch.is_instance_of::<PyInt>() {
        duplex.set_item("epoch", epoch)?
    }
    if let Some(turn) = tx.model_turn {
        duplex.set_item("turn_id", turn)?
    }
    for key in ["session_config", "runtime_config"] {
        if let Ok(config) = get(owner, key)?.cast::<PyDict>() {
            duplex.set_item(key, config.copy()?)?
        }
    }
    Ok(())
}

pub(super) fn duplex<'py>(
    tx: &mut Transaction<'py>,
    buffer: &Bound<'py, PyDict>,
    unit: &Unit,
    speech: &Speech<'py>,
    special: &Special,
    aligned: bool,
) -> PyResult<Vec<i64>> {
    let py = buffer.py();
    buffer.set_item("stream_output", true)?;
    buffer.set_item("native_duplex", true)?;
    data_plane(tx, buffer)?;
    let state = tx.cursor.as_mut().ok_or_else(duplex::missing)?;
    state.condition_seq = state
        .condition_seq
        .checked_add(1)
        .ok_or_else(duplex::missing)?;
    let meta = group(buffer, "meta")?;
    let fields = PyList::new(py, ["llm_output_text"])?;
    fields.append(vec!["meta", "native_duplex_segment_text"])?;
    meta.set_item("override_keys", fields)?;
    meta.set_item("native_duplex_segment_text", &unit.text)?;
    if let Some(turn) = special.turn_end {
        meta.set_item("turn_eos_token_id", turn)?
    }
    let start = unit.start || speech.restart;
    meta.set_item("turn_start", start)?;
    if start {
        meta.set_item("replace_streaming_prompt", true)?
    }
    if aligned {
        meta.set_item("unit_aligned", true)?
    }
    if speech.segment {
        meta.set_item("segment_end", true)?
    }
    meta.set_item("speech_flush", speech.flush)?;
    meta.set_item("text_without_audio", special.delegation())?;
    meta.set_item("turn_end", speech.end)?;
    meta.set_item("turn_text_ends_sentence", speech.sentence)?;
    meta.set_item("streaming_condition_seq", state.condition_seq)?;
    let budget = if speech.end && !speech.flush && !aligned {
        UNIT_BUDGET * 4
    } else {
        UNIT_BUDGET
    };
    meta.set_item("next_stage_generation_tokens", budget)?;
    let suffix = if speech.flush {
        1
    } else if aligned {
        1 + usize::from(speech.end)
    } else {
        1 + usize::from(speech.ids.is_empty() || speech.sentence)
    };
    let ids = condition(buffer, &speech.ids, &speech.hidden, suffix)?;
    if speech.end {
        tx.next_turn()?
    }
    Ok(ids)
}
