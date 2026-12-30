// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! /v1/live/sessions emits each completed unit independently. Previous
//! speaking units determine the context reset; intervening listens do not.

use super::*;

pub(super) fn unit<'py>(
    torch: Torch<'_, 'py>,
    marker: &Bound<'py, PyAny>,
    mm: &Bound<'py, PyAny>,
    output: &Bound<'py, PyAny>,
) -> PyResult<Payload<'py>> {
    let py = output.py();
    let ids = tokens::output(output, true)?;
    let token = |name: &str| {
        py.import("builtins")?
            .call_method1("int", (marker.get_item(name)?,))?
            .extract::<i64>()
    };
    let listen = token("listen")?;
    let eos = token("turn_eos")?;
    let stops = [listen, token("chunk_eos")?, token("chunk_tts_eos")?];
    let Some(&last) = ids.last() else {
        return Ok(None);
    };
    if !stops.contains(&last) || last == listen {
        return Ok(None);
    }
    let ends: Vec<_> = ids
        .iter()
        .enumerate()
        .filter_map(|(i, id)| stops.contains(id).then_some(i))
        .collect();
    let start = |index: usize| if index == 0 { 0 } else { ends[index - 1] + 1 };
    let spoken = &ids[start(ends.len() - 1)..ids.len() - 1];
    let turn_end = spoken.last() == Some(&eos);
    let mut turn_start = true;
    for i in (0..ends.len() - 1).rev() {
        if ids[ends[i]] == listen {
            continue;
        }
        turn_start = ids[start(i)..ends[i]].last() == Some(&eos);
        break;
    }
    let live = PyDict::new(py);
    let condition = spoken.get(1..).unwrap_or_default();
    live.set_item("token_ids", condition)?;
    let rows = if !spoken.is_empty() {
        let ledger = Ledger::read(mm, output)?.ok_or_else(|| {
            PyValueError::new_err("MiniCPM-o Live Talker handoff has no thinker latent")
        })?;
        Some(ledger.unit(torch, spoken, 0..spoken.len(), true)?)
    } else {
        None
    };
    if let Some(rows) = rows.filter(|_| !condition.is_empty()) {
        let rows = cpu(&slice(&rows, 1, spoken.len() as isize)?)?;
        live.set_item("hidden_states", rows.call_method0("tolist")?)?;
    } else {
        live.set_item("hidden_states", PyList::empty(py))?;
    }
    live.set_item("turn_start", turn_start)?;
    live.set_item("turn_end", turn_end)?;
    live.set_item("codec_max", UNIT_BUDGET)?;
    live.set_item(
        "codec_min",
        if turn_start || turn_end {
            0
        } else {
            UNIT_BUDGET
        },
    )?;
    let buffer = PyDict::new(py);
    buffer.set_item("minicpmo_live", live)?;
    if turn_start {
        group(&buffer, "meta")?.set_item("replace_streaming_prompt", true)?
    }
    prompt(&buffer, &vec![0; condition.len() + 1], None).map(Some)
}
