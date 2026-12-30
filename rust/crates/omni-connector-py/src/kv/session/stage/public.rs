// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Validate self-contained inputs returned by a public run() call.
//! These can supply data only. Endpoint authority stays in the engine.
use super::*;

fn data_only(value: &Bound<'_, PyAny>, depth: usize, budget: &mut usize) -> PyResult<()> {
    if depth > 64 || *budget == 0 {
        return Err(invalid("external diffusion data exceeds structural limits"));
    }
    *budget -= 1;
    if let Ok(map) = value.cast::<PyDict>() {
        if map.contains("key")?
            && (map.contains("metadata")?
                || map.contains("size_bytes")?
                || map.contains("from_stage")?
                || map.contains("to_stage")?
                || map.contains("payload_keys")?)
        {
            return Err(invalid(
                "external diffusion data contains a connector descriptor",
            ));
        }
        for (key, v) in map.iter() {
            if let Ok(name) = key.extract::<&str>() {
                if matches!(
                    name,
                    HANDLE
                        | MARKER
                        | "stage_payload_receipt"
                        | "return_stage_payload"
                        | "_stage_payload_tag"
                        | "payload_sender_info"
                        | "kv_sender_info"
                        | "kv_transfer_params"
                        | "ordered_identity"
                        | "ordered_incarnation"
                        | "sender_host"
                        | "sender_zmq_port"
                        | "source_host"
                        | "source_port"
                        | "shm_name"
                        | "shm_key"
                        | "shm_path"
                        | "agent_metadata"
                        | "descriptor_groups"
                        | "transfer_id"
                        | "remote_engine_id"
                        | "remote_bootstrap_addr"
                ) {
                    return Err(invalid(
                        "external diffusion inputs cannot select connector objects",
                    ));
                }
            }
            data_only(&v, depth + 1, budget)?;
        }
    } else if value.is_instance_of::<PyTuple>() || value.is_instance_of::<PyList>() {
        for v in value.try_iter()? {
            data_only(&v?, depth + 1, budget)?;
        }
    }
    Ok(())
}

pub(super) fn external<'py>(
    prompt: &Bound<'py, PyDict>,
    request: &str,
    stage: u32,
    inputs: Vec<String>,
    optional: Vec<String>,
    frame: Option<&Bound<'py, PyBytes>>,
    original: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyDict>, Option<Bound<'py, PyBytes>>)> {
    let py = prompt.py();
    let mut budget = 1 << 20;
    data_only(prompt, 0, &mut budget)?;
    if let Some(original) = original.filter(|p| !p.is(prompt)) {
        data_only(original, 0, &mut budget)?;
    }
    let payload = if let Some(raw) = frame {
        if raw.as_bytes().len() > codec::MAX_FRAME_BYTES {
            return Err(invalid("oversized external worker frame"));
        }
        let data = codec::decode(py, raw.as_bytes())?
            .into_bound(py)
            .cast_into::<PyDict>()?;
        data_only(&data, 0, &mut budget)?;
        worker::validate_frame(&data)?;
        crate::policy::validate_worker_frame(&data)?;
        data
    } else {
        prompt.clone()
    };
    let mut fields = Vec::new();
    for field in inputs {
        if payload.get_item(&field)?.is_some_and(|v| !v.is_none()) {
            fields.push(field);
        } else if !optional.contains(&field) {
            return Err(invalid(format!(
                "missing required external stage field {field}"
            )));
        }
    }
    if fields.is_empty() || frame.is_some() {
        return Ok((prompt.clone(), None));
    }
    let source = stage
        .checked_sub(1)
        .ok_or_else(|| invalid("no previous diffusion source"))?;
    receipt::inline(prompt, request, source, stage, fields)
}
