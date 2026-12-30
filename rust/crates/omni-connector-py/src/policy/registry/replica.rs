// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Replica identity is attached to one EngineCore admission. It never
//! changes the SHM key, the external request ID, or a CFG companion suffix.

mod control;
mod frames;
mod watch;
use super::*;
use pyo3::types::{PyBytes, PyInt, PyTuple};
use std::sync::atomic::AtomicU64;

#[pyclass(frozen, module = "_omni_shm")]
pub(crate) struct ReplicaOwner {
    #[pyo3(get)]
    stage: u32,
    #[pyo3(get)]
    replica: u32,
    enrollment: String,
    incarnation: String,
    widths: Vec<u32>,
    #[pyo3(get)]
    resource_ids: bool,
    ordinal: AtomicU64,
}

fn uuid4(value: &str) -> bool {
    let bytes = value.as_bytes();
    bytes.len() == 32
        && bytes[12] == b'4'
        && matches!(bytes[16], b'8' | b'9' | b'a' | b'b')
        && bytes
            .iter()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
}

#[pymethods]
impl ReplicaOwner {
    #[new]
    #[pyo3(signature=(stage, replica, enrollment, incarnation, widths, *, duplex=false))]
    fn new(
        stage: u32,
        replica: u32,
        enrollment: String,
        incarnation: String,
        widths: Vec<u32>,
        duplex: bool,
    ) -> PyResult<Self> {
        if widths.contains(&0)
            || widths
                .get(stage as usize)
                .is_none_or(|count| replica >= *count)
            || !uuid4(&enrollment)
            || !uuid4(&incarnation)
            || enrollment == incarnation
        {
            return Err(PyValueError::new_err("invalid native replica identity"));
        }
        Ok(Self {
            stage,
            replica,
            enrollment,
            incarnation,
            widths,
            resource_ids: duplex && stage == 0,
            ordinal: AtomicU64::new(0),
        })
    }

    #[staticmethod]
    fn check_layout(graph: &Bound<'_, PyList>, widths: Vec<u32>) -> PyResult<bool> {
        let roles = Projection::all(graph)?;
        // The projection has already checked exact hooks, pairing, source
        // indices, session constraints, and both ends of each transport.
        let supported = match (roles.as_slice(), widths.as_slice()) {
            ([source, _], [1, 2]) => matches!(
                source.node.model_stage.as_str(),
                "ace_music_flash_ar" | "cosyvoice3_talker" | "moss_tts_local"
            ),
            ([_, talker, _], [1, 1, 2 | 4] | [1, 2 | 3, 2] | [1, 4, 1]) => {
                talker.node.processor.as_deref() == Some(minicpm::STREAM)
            }
            _ => false,
        };
        let duplex = matches!(roles.as_slice(), [_, talker, _]
            if talker.node.session == "duplex" && talker.node.input.as_deref() == Some(MINI45.path));
        if !supported
            || roles
                .iter()
                .any(|stage| !stage.node.async_chunk || (!duplex && stage.node.session != "turn"))
        {
            return Err(PyValueError::new_err(
                "unsupported rust_full replica layout or mode",
            ));
        }
        Ok(duplex)
    }

    // Local scheduler and model consumers of a resident language request
    // need the session resource; the connector always keeps the pure UUID.
    fn resource(&self, py: Python<'_>, worker_id: &str) -> PyResult<Option<Py<PyAny>>> {
        if !self.resource_ids {
            return Err(PyValueError::new_err("invalid native duplex language key"));
        }
        resource(py, worker_id)
    }

    /// Only the mixed MiniCPM language source broadcasts scheduler controls.
    fn validate_mixed_input(&self, buffer: &Bound<'_, PyAny>) -> PyResult<()> {
        if self.resource_ids && self.widths == [1, 4, 1] && !buffer.is_none() {
            control::validate_input(buffer)?;
        }
        Ok(())
    }

    fn ticket<'py>(&self, frame: &Bound<'py, PyAny>) -> PyResult<(u64, Bound<'py, PyBytes>)> {
        frames::issue(self, frame)
    }

    #[staticmethod]
    fn frame_reader(enrollment: String, incarnation: String) -> PyResult<frames::Reader> {
        frames::Reader::new(enrollment, incarnation)
    }

    fn report(&self) -> (u32, u32, &str, &str, Vec<u32>) {
        (
            self.stage,
            self.replica,
            &self.enrollment,
            &self.incarnation,
            self.widths.clone(),
        )
    }

    fn stamp(&self, py: Python<'_>, wire: String) -> PyResult<(String, u32, u32, &str)> {
        if self.resource_ids {
            self.resource(py, &wire)?;
        } else if !uuid4(&wire) {
            return Err(PyValueError::new_err("invalid native worker stream"));
        }
        Ok((wire, self.stage, self.replica, &self.incarnation))
    }

    fn check(&self, wire: &str, stamp: &Bound<'_, PyAny>) -> PyResult<()> {
        let valid = stamp.cast::<PyTuple>().is_ok_and(|s| {
            s.len() == 4
                && s.get_item(1)
                    .is_ok_and(|v| v.is_exact_instance_of::<PyInt>())
                && s.get_item(2)
                    .is_ok_and(|v| v.is_exact_instance_of::<PyInt>())
                && s.extract::<(String, u32, u32, String)>().is_ok_and(
                    |(key, stage, replica, nonce)| {
                        stage == self.stage
                            && replica == self.replica
                            && nonce == self.incarnation
                            && if self.resource_ids {
                                key.strip_prefix(wire)
                                    .is_some_and(|rest| rest.starts_with('.'))
                                    && self.resource(stamp.py(), &key).is_ok()
                            } else {
                                key == wire
                            }
                    },
                )
        });
        if !valid || !uuid4(wire) {
            return Err(PyValueError::new_err(
                "missing, stale or misrouted native replica admission",
            ));
        }
        Ok(())
    }
}

fn resource(py: Python<'_>, worker_id: &str) -> PyResult<Option<Py<PyAny>>> {
    let invalid = || PyValueError::new_err("invalid native duplex language key");
    let (wire, suffix) = worker_id.split_once('.').ok_or_else(invalid)?;
    if !uuid4(wire) {
        return Err(invalid());
    }
    if suffix == "turn" {
        return Ok(None);
    }
    // Reuse the engine's canonical resource grammar (including base64
    // validation). This path never runs for ordinary worker admissions.
    let fields = py
        .import("vllm_omni.engine.duplex.contracts")?
        .getattr("parse_duplex_resource_request_id")?
        .call1((suffix,))?;
    if fields.is_none() || !fields.getattr("session_id")?.is_truthy()? {
        return Err(invalid());
    }
    let epoch = fields.getattr("epoch")?;
    if epoch.lt(0)? || !suffix.ends_with(&format!(".e.{}.r.stage0", epoch)) {
        return Err(invalid());
    }
    Ok(Some(fields.unbind()))
}
