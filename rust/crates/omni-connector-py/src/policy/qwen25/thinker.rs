// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Align sampled IDs with the hidden states actually represented by
//! prefill and decode. A closing sample has no subsequent forward pass.

use super::*;

fn contains(values: &Bound<'_, PyAny>, last: i64) -> PyResult<bool> {
    if values.is_truthy()? {
        for item in values.try_iter()? {
            let value = item?;
            if value.is_instance_of::<PyInt>() && value.eq(last)? {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

fn stop_token(request: &Bound<'_, PyAny>, last: i64) -> PyResult<bool> {
    let params = attr(request, "sampling_params")?;
    if params.is_none() {
        return Ok(false);
    }
    if contains(&attr(&params, "stop_token_ids")?, last)? {
        return Ok(true);
    }
    if attr(&params, "ignore_eos")?.is_truthy()? {
        return Ok(false);
    }
    for name in ["eos_token_id", "_eos_token_id"] {
        let value = attr(&params, name)?;
        if value.is_instance_of::<PyInt>() && value.eq(last)? {
            return Ok(true);
        }
    }
    let all = attr(&params, "all_stop_token_ids")?;
    if all.is_truthy()? {
        contains(&all, last)
    } else {
        contains(&attr(&params, "_all_stop_token_ids")?, last)
    }
}

enum Finish {
    Stop,
    Length,
    Other,
}
fn finish(request: &Bound<'_, PyAny>, tokens: &[i64]) -> PyResult<Finish> {
    let status = attr(request, "status")?;
    if !status.is_none() {
        let name = attr(&status, "name")?;
        let label = if name.is_truthy()? {
            name.str()?.to_string()
        } else {
            let text = status.str()?;
            text.to_str()?
                .rsplit('.')
                .next()
                .unwrap_or_default()
                .to_owned()
        };
        match label.as_str() {
            "FINISHED_STOPPED" => return Ok(Finish::Stop),
            "FINISHED_LENGTH_CAPPED" => return Ok(Finish::Length),
            "" => {}
            _ => return Ok(Finish::Other),
        }
    }
    if let Some(&last) = tokens.last() {
        if stop_token(request, last)? {
            return Ok(Finish::Stop);
        }
    }
    Ok(Finish::Other)
}

fn hidden(
    packet: &Bound<'_, PyDict>,
    group_name: &str,
    field: &str,
    tensor: Bound<'_, PyAny>,
) -> PyResult<()> {
    let target = group(packet, group_name)?;
    let shape = tensor.getattr("shape")?.extract::<Vec<usize>>()?;
    target.set_item(field, tensor)?;
    target.set_item(format!("{field}_shape"), shape)
}

pub(super) fn build<'py>(
    torch: Torch<'_, 'py>,
    step: &mut Step<'_, 'py>,
) -> PyResult<Payload<'py>> {
    let py = step.request.py();
    if !step.output.is_instance_of::<PyDict>() {
        log(
            py,
            "warning",
            "Qwen2.5-Omni missing thinker output dictionary",
        )?;
        return Ok(None);
    }
    let tensor = get(step.output, "hidden")?;
    if !torch.is_tensor(&tensor)? {
        log(py, "warning", "Qwen2.5-Omni missing thinker hidden states")?;
        return Ok(None);
    }
    let prompt = ids(&attr(step.request, "prompt_token_ids")?)?;
    let generated = generated(step)?;
    let combined = if step.history.is_some() {
        prompt.len() + generated.len()
    } else {
        let all = ids(&attr(step.request, "all_token_ids")?)?;
        if all.is_empty() {
            prompt.len() + generated.len()
        } else {
            all.len()
        }
    };
    let finish = finish(step.request, &generated)?;
    let skip = usize::from(matches!(finish, Finish::Stop));
    let limit = combined.saturating_sub(skip);
    if limit == 0 {
        log(py, "warning", "Qwen2.5-Omni empty aligned thinker input")?;
        return Ok(None);
    }
    let matrix = cpu(&tensor)?.call_method1("to", (torch.0.getattr("float32")?,))?;
    let count = matrix.getattr("shape")?.get_item(0)?.extract::<usize>()?;
    if count > limit {
        log(py, "warning", "Qwen2.5-Omni trimming excess hidden rows")?;
    }
    let available = count.min(limit);
    if available < prompt.len() {
        log(py, "warning", "Qwen2.5-Omni incomplete thinker prefill")?;
        return Ok(None);
    }
    let decode = available - prompt.len();
    let sampled = generated.len().saturating_sub(skip);
    if sampled > decode {
        let level = if matches!(finish, Finish::Length) && sampled - decode == 1 {
            "debug"
        } else {
            "warning"
        };
        log(
            py,
            level,
            "Qwen2.5-Omni trimming trailing token IDs without decode rows",
        )?;
    }

    let represented = &generated[..sampled.min(decode)];
    // Replay preserves the control's zero-row payload. At a live terminal
    // the Talker always reads output_token_ids[0] during prefill. Report
    // this request's error before allocating a packet index or publishing.
    if step.history.is_some() && step.finished && !prompt.is_empty() && represented.is_empty() {
        step.counts.qwen25_empty_decode += 1;
        return Err(PyValueError::new_err(
            "Qwen2.5-Omni speech handoff needs at least one represented decode row",
        ));
    }
    let packet = PyDict::new(py);
    let boundary = prompt.len() as isize;
    hidden(
        &packet,
        "hidden_states",
        "output",
        slice(&matrix, boundary, boundary + represented.len() as isize)?,
    )?;
    hidden(&packet, "embed", "prefill", slice(&matrix, 0, boundary)?)?;
    let ids = group(&packet, "ids")?;
    ids.set_item("prompt", prompt)?;
    ids.set_item("output", represented)?;
    Ok(Some(packet))
}
