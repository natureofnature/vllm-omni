// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Validate self-contained inputs returned by a public run() call.
//! These can supply data only. Endpoint authority stays in the engine.
use super::*;

/// A checked immutable frame. It owns no request, stream or transport
/// capability. Only the engine loop can bind it to an admitted request.
#[pyclass(frozen, module = "_omni_shm")]
pub(super) struct PreparedFrame {
    raw: Py<PyBytes>,
    pub(super) digest: String,
    remaining: usize,
    fields: Vec<String>,
}

#[pymethods]
impl PreparedFrame {
    #[getter]
    fn data(&self, py: Python<'_>) -> Py<PyBytes> {
        self.raw.clone_ref(py)
    }
}

pub(super) fn prepare(raw: &Bound<'_, PyBytes>) -> PyResult<PreparedFrame> {
    let bytes = raw.as_bytes();
    if bytes.len() > codec::MAX_FRAME_BYTES {
        return Err(invalid("oversized external worker frame"));
    }
    let py = raw.py();
    let data = codec::decode_worker_frame(raw)?
        .into_bound(py)
        .cast_into::<PyDict>()?;
    let mut budget = 1 << 20;
    data_only(&data, 0, &mut budget)?;
    worker::validate_frame(&data)?;
    crate::policy::validate_worker_frame(&data)?;
    let fields = data
        .iter()
        .filter(|(_, value)| !value.is_none())
        .map(|(key, _)| key.extract::<String>())
        .collect::<PyResult<_>>()?;
    let digest = py.detach(|| format!("{:x}", Sha256::digest(bytes)));
    Ok(PreparedFrame {
        raw: raw.clone().unbind(),
        digest,
        remaining: budget,
        fields,
    })
}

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
    frame: Option<&Bound<'py, PreparedFrame>>,
    original: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyDict>, Option<Bound<'py, PyBytes>>)> {
    // The immutable frame and both mutable prompts share one structural
    // allowance even though their validation occurs on different threads.
    let mut budget = frame.map_or(1 << 20, |row| row.get().remaining);
    data_only(prompt, 0, &mut budget)?;
    if let Some(original) = original.filter(|p| !p.is(prompt)) {
        data_only(original, 0, &mut budget)?;
    }
    let mut fields = Vec::new();
    for field in inputs {
        let present = match frame {
            Some(row) => row.get().fields.contains(&field),
            None => prompt.get_item(&field)?.is_some_and(|v| !v.is_none()),
        };
        if present {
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
