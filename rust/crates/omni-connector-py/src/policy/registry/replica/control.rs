// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Rank-invariant control fields, including the nested MiniCPM window plan.
//! No tensor data access, device synchronization or model data serialization.
use super::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyString};
use sha2::{Digest, Sha256};

const MAX_DEPTH: usize = 48;

// Admission walks a single request with the existing wire limits. It
// neither creates a digest nor consumes scheduler ordinals. Scheduler-owned
// positional data and other requests do not count against that request.
struct Budget {
    nodes: usize,
    bytes: usize,
    ancestors: [usize; MAX_DEPTH + 1],
}

enum Sink<'a> {
    Check(&'a mut Budget),
    Hash(&'a mut Sha256),
}

impl Sink<'_> {
    fn update(&mut self, data: impl AsRef<[u8]>) {
        if let Self::Hash(hash) = self {
            hash.update(data);
        }
    }

    fn charge(&mut self, size: usize) -> PyResult<()> {
        if let Self::Check(budget) = self {
            budget.bytes = budget
                .bytes
                .checked_sub(size)
                .ok_or_else(|| PyValueError::new_err("mixed control byte limit exceeded"))?;
        }
        Ok(())
    }
}

pub(super) fn validate_input(buffer: &Bound<'_, PyAny>) -> PyResult<()> {
    if !buffer.is_instance_of::<PyDict>() {
        return Err(PyValueError::new_err("expected a mixed control mapping"));
    }
    let mut budget = Budget {
        nodes: crate::codec::MAX_FRAME_NODES,
        bytes: crate::codec::MAX_FRAME_BYTES,
        ancestors: [0; MAX_DEPTH + 1],
    };
    // As in fields(), the complete model_intermediate_buffer is depth 0.
    value(&mut Sink::Check(&mut budget), buffer, 0)
}

fn bytes(hash: &mut Sink<'_>, tag: u8, body: &[u8]) -> PyResult<()> {
    hash.charge(body.len())?;
    hash.update([tag]);
    hash.update((body.len() as u64).to_le_bytes());
    hash.update(body);
    Ok(())
}

fn value(hash: &mut Sink<'_>, obj: &Bound<'_, PyAny>, depth: usize) -> PyResult<()> {
    if depth > MAX_DEPTH {
        return Err(PyValueError::new_err("mixed control nesting too deep"));
    }
    if let Sink::Check(budget) = hash {
        budget.nodes = budget
            .nodes
            .checked_sub(1)
            .ok_or_else(|| PyValueError::new_err("mixed control node limit exceeded"))?;
        // Count repeated subtrees in full; only a reference to an active
        // ancestor would recurse forever when serialized or snapshotted.
        let id = obj.as_ptr() as usize;
        if budget.ancestors[..depth].contains(&id) {
            return Err(PyValueError::new_err("cyclic mixed control"));
        }
        budget.ancestors[depth] = id;
    }
    if obj.is_none() {
        hash.update(b"n");
    } else if obj.is_instance_of::<PyBool>() {
        hash.update(if obj.is_truthy()? { b"y" } else { b"f" });
    } else if obj.is_instance_of::<PyInt>() {
        bytes(hash, b'i', obj.str()?.to_str()?.as_bytes())?;
    } else if obj.is_instance_of::<PyFloat>() {
        hash.update(b"d");
        hash.update(obj.extract::<f64>()?.to_le_bytes());
    } else if let Ok(text) = obj.cast::<PyString>() {
        bytes(hash, b's', text.to_str()?.as_bytes())?;
    } else if let Ok(blob) = obj.cast::<PyBytes>() {
        bytes(hash, b'b', blob.as_bytes())?;
    } else if let Ok(mapping) = obj.cast::<PyDict>() {
        hash.update(b"{");
        for (key, item) in mapping.iter() {
            value(hash, &key, depth + 1)?;
            value(hash, &item, depth + 1)?;
        }
        hash.update(b"}");
    } else if obj.is_instance_of::<PyTuple>() || obj.is_instance_of::<PyList>() {
        hash.update(if obj.is_instance_of::<PyTuple>() {
            b"("
        } else {
            b"["
        });
        for item in obj.try_iter()? {
            value(hash, &item?, depth + 1)?;
        }
        hash.update(b"]");
    } else {
        let ty = obj.get_type();
        let name = ty.name()?;
        let module = ty.module()?;
        let name = name.to_str()?;
        let module = module.to_str()?;
        match (module, name) {
            ("vllm_omni.engine.duplex.contracts", "DuplexFence") => {
                hash.update(b"F");
                for field in ["session_id", "epoch", "turn_id"] {
                    value(hash, &obj.getattr(field)?, depth + 1)?;
                }
            }
            ("vllm.v1.token_buffer", "TokenBuffer") | ("array", "array") => {
                bytes(
                    hash,
                    b'a',
                    obj.getattr("typecode")?.extract::<&str>()?.as_bytes(),
                )?;
                if matches!(hash, Sink::Check(_)) {
                    hash.charge(
                        obj.len()?
                            .saturating_mul(obj.getattr("itemsize")?.extract()?),
                    )?;
                } else {
                    bytes(
                        hash,
                        b'A',
                        obj.call_method0("tobytes")?.cast::<PyBytes>()?.as_bytes(),
                    )?;
                }
            }
            ("torch", "Tensor") | ("numpy", "ndarray") => {
                hash.update(b"M");
                bytes(hash, b'm', module.as_bytes())?;
                bytes(
                    hash,
                    b't',
                    obj.getattr("dtype")?.str()?.to_str()?.as_bytes(),
                )?;
                value(hash, &obj.getattr("shape")?, depth + 1)?;
            }
            ("PIL.Image", "Image") => {
                hash.update(b"I");
                value(hash, &obj.getattr("size")?, depth + 1)?;
                value(hash, &obj.getattr("mode")?, depth + 1)?;
            }
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unsupported mixed control type {module}.{name}"
                )))
            }
        }
    }
    Ok(())
}

fn fields(hash: &mut Sha256, obj: &Bound<'_, PyAny>, names: &[&str]) -> PyResult<()> {
    for &name in names {
        value(&mut Sink::Hash(hash), &obj.getattr(name)?, 0)?;
    }
    Ok(())
}

fn check_auxiliary(obj: &Bound<'_, PyAny>) -> PyResult<()> {
    if !obj.is_none() {
        // Same root-section rules as StagePool and EngineCore ingress. No
        // secondary carrier may inject a model session after validation.
        obj.py()
            .import("vllm_omni.worker.rust_replicas")?
            .call_method1("validate_language_metadata", (obj,))?;
    }
    Ok(())
}

pub(super) fn new_row(hash: &mut Sha256, row: &Bound<'_, PyAny>) -> PyResult<()> {
    check_auxiliary(&row.getattr("additional_information")?)?;
    fields(
        hash,
        row,
        &[
            "num_computed_tokens",
            "block_ids",
            "prefill_token_ids",
            "prompt_token_ids",
            "prompt_is_token_ids",
            "replay_start",
            "resumable",
            "return_hidden_states",
            "segment_generation",
            "client_index",
            "model_intermediate_buffer",
        ],
    )
}

pub(super) fn positions(hash: &mut Sha256, frame: &Bound<'_, PyAny>) -> PyResult<()> {
    let cached = frame.getattr("scheduled_cached_reqs")?;
    fields(
        hash,
        &cached,
        &[
            "new_token_ids",
            "new_block_ids",
            "num_computed_tokens",
            "num_output_tokens",
        ],
    )?;
    if cached.hasattr("additional_information")? {
        let updates = cached.getattr("additional_information")?;
        if !updates.is_none() {
            for (key, info) in updates.cast::<PyDict>()?.iter() {
                resource(frame.py(), key.extract()?)?;
                value(&mut Sink::Hash(hash), &key, 0)?;
                check_auxiliary(&info)?;
            }
        }
    }
    fields(
        hash,
        frame,
        &[
            "scheduled_spec_decode_tokens",
            "scheduled_encoder_inputs",
            "new_block_ids_to_zero",
            "kv_cache_block_copies",
            "free_encoder_mm_hashes",
            "num_spec_tokens_to_schedule",
            "skip_drafts",
            "has_structured_output_requests",
            "has_structured_output_spec_decode",
            "pending_structured_output_tokens",
            "has_sync_kv_loads",
            "has_pending_kv_transfers",
            "encoder_cache_epoch",
        ],
    )
}
