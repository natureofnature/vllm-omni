// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Native endpoint selection and stage-local routing. A normalized spec is
//! still serializable for propagation to another stage or a headless worker.

use super::store;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict};

#[derive(PartialEq)]
pub(super) enum Kind {
    Shm,
    Store(store::Config),
    #[cfg(feature = "control-zmq")]
    Nixl(super::device::nixl::Config),
    #[cfg(feature = "control-zmq")]
    Push(super::device::push::Config),
    #[cfg(feature = "control-zmq")]
    Read(Box<super::device::read::Config>),
}

pub(super) struct Spec {
    pub kind: Kind,
    pub stage: Option<u32>,
    pub scope: Option<String>,
    pub atomic: bool,
    pub wakeups: bool,
}

pub(crate) fn is_device_read(name: &str) -> bool {
    matches!(
        name,
        "YuanrongTransferEngineConnector" | "MoriTransferEngineConnector"
    )
}

fn stage_id(value: &Bound<'_, PyAny>) -> PyResult<i64> {
    if !value.is_instance_of::<PyBool>() {
        if let Ok(id) = value.extract::<i64>() {
            return Ok(id);
        }
        if let Ok(s) = value.extract::<&str>() {
            if let Ok(id) = s.parse::<i64>() {
                return Ok(id);
            }
        }
    }
    Err(PyValueError::new_err("expected integer stage ID"))
}

fn role(value: &str) -> PyResult<()> {
    match value {
        "sender" | "receiver" | "auto" | "none" => Ok(()),
        _ => Err(PyValueError::new_err("unsupported native connector role")),
    }
}

impl Spec {
    pub fn parse(name: &str, extra: &Bound<'_, PyDict>) -> PyResult<Self> {
        let kind = match name {
            "SharedMemoryConnector" => Kind::Shm,
            "MooncakeStoreConnector" => Kind::Store(store::Config::mooncake(extra)?),
            "YuanrongConnector" => Kind::Store(store::Config::yuanrong(extra)?),
            #[cfg(feature = "control-zmq")]
            "YuanrongTransferEngineConnector" | "MoriTransferEngineConnector" => Kind::Read(
                Box::new(super::device::read::Config::parse(name, extra, false)?),
            ),
            #[cfg(not(feature = "control-zmq"))]
            "YuanrongTransferEngineConnector" | "MoriTransferEngineConnector" => {
                return Err(PyValueError::new_err(
                    "native device READ requires a build with --features control-zmq",
                ))
            }
            #[cfg(feature = "control-zmq")]
            "NixlConnector" => Kind::Nixl(super::device::nixl::Config::parse(extra)?),
            #[cfg(feature = "control-zmq")]
            "MooncakeTransferEngineConnector" => {
                Kind::Push(super::device::push::Config::parse(extra)?)
            }
            #[cfg(not(feature = "control-zmq"))]
            "MooncakeTransferEngineConnector" => {
                return Err(PyValueError::new_err(
                    "native Mooncake transfer requires a build with --features control-zmq",
                ))
            }
            #[cfg(not(feature = "control-zmq"))]
            "NixlConnector" => {
                return Err(PyValueError::new_err(
                    "native NixlConnector requires a build with --features control-zmq",
                ))
            }
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unsupported native connector: {name}"
                )))
            }
        };
        Self::validated(kind, extra)
    }

    fn validated(kind: Kind, extra: &Bound<'_, PyDict>) -> PyResult<Self> {
        if let Some(value) = extra.get_item("implementation")? {
            if !value.eq("rust")? {
                return Err(PyValueError::new_err(
                    "native connector requires implementation=rust",
                ));
            }
        }
        if let Some(value) = extra.get_item("role")? {
            role(value.extract()?)?;
        }
        let stage = match extra.get_item("stage_id")? {
            Some(value) if !value.is_none() => match stage_id(&value)? {
                -1 => None,
                id => Some(
                    u32::try_from(id)
                        .map_err(|_| PyValueError::new_err("invalid native stage_id"))?,
                ),
            },
            _ => None,
        };
        let scope = extra
            .get_item("wakeup_scope")?
            .filter(|s| !s.is_none())
            .map(|s| s.extract::<String>())
            .transpose()?;
        if scope.as_ref().is_some_and(|s| s.trim().is_empty()) {
            return Err(PyValueError::new_err("wakeup_scope must not be blank"));
        }
        let atomic = extra
            .get_item("atomic_chunk_shm")?
            .map(|v| v.extract::<bool>())
            .transpose()?
            .unwrap_or(false);
        let wakeups = std::env::var("VLLM_OMNI_SHM_WAKEUP").map_or(true, |v| v == "1");
        Ok(Self {
            kind,
            stage,
            scope,
            atomic,
            wakeups,
        })
    }
}

#[pyfunction]
#[pyo3(signature=(name, extra, *, stage_id=None, role=None, from_stage=None, to_stage=None, purpose=None, local_rank=0, replica_id=0, request_scoped=false))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_native_spec<'py>(
    name: &str,
    extra: &Bound<'py, PyDict>,
    stage_id: Option<u32>,
    role: Option<&str>,
    from_stage: Option<u32>,
    to_stage: Option<u32>,
    purpose: Option<&str>,
    local_rank: u32,
    replica_id: u32,
    request_scoped: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let out = bind_direction(extra, stage_id, role, from_stage, to_stage)?;
    #[cfg(feature = "control-zmq")]
    if is_device_read(name) {
        if let Some(purpose) = purpose {
            super::device::route::project_read(&out, purpose, local_rank, replica_id)?;
        }
    }
    #[cfg(feature = "control-zmq")]
    if name == "NixlConnector" {
        if let Some(purpose) = purpose {
            super::device::route::project(&out, purpose, local_rank, replica_id, request_scoped)?;
        }
    }
    #[cfg(feature = "control-zmq")]
    if name == "MooncakeTransferEngineConnector" {
        if let Some(purpose) = purpose {
            super::device::route::project_pair(&out, purpose, local_rank, replica_id)?;
        }
    }
    #[cfg(not(feature = "control-zmq"))]
    let _ = (purpose, local_rank, replica_id, request_scoped);
    Spec::parse(name, &out)?;
    out.set_item("implementation", "rust")?;
    Ok(out)
}

fn bind_direction<'py>(
    extra: &Bound<'py, PyDict>,
    stage_id: Option<u32>,
    role: Option<&str>,
    from_stage: Option<u32>,
    to_stage: Option<u32>,
) -> PyResult<Bound<'py, PyDict>> {
    let out = extra.copy()?;
    for (field, id) in [
        ("stage_id", stage_id),
        ("from_stage", from_stage),
        ("to_stage", to_stage),
    ] {
        if let Some(id) = id {
            if let Some(existing) = extra.get_item(field)?.filter(|v| !v.is_none()) {
                if self::stage_id(&existing)? != i64::from(id) {
                    return Err(PyValueError::new_err(format!("conflicting native {field}")));
                }
            }
            out.set_item(field, id)?;
        }
    }
    let inferred = match (stage_id, from_stage, to_stage) {
        (Some(stage), Some(from), Some(to)) if from != to => {
            if stage == from {
                Some("sender")
            } else if stage == to {
                Some("receiver")
            } else {
                return Err(PyValueError::new_err(
                    "native stage is not on the requested route",
                ));
            }
        }
        _ => None,
    };
    if role
        .zip(inferred)
        .is_some_and(|(a, b)| a != b && a != "auto")
    {
        return Err(PyValueError::new_err("native role does not match route"));
    }
    if let Some(role) = inferred.or(role) {
        if let Some(previous) = extra.get_item("role")? {
            if !previous.eq(role)? && !previous.eq("auto")? {
                return Err(PyValueError::new_err("conflicting native connector role"));
            }
        }
        out.set_item("role", role)?;
    }
    Ok(out)
}

#[cfg(feature = "control-zmq")]
pub(super) fn ordered_read(
    source: u32,
    target: u32,
    name: &str,
    extra: &Bound<'_, PyDict>,
    sending: bool,
) -> PyResult<Spec> {
    let out = bind_direction(
        extra,
        Some(if sending { source } else { target }),
        None,
        Some(source),
        Some(target),
    )?;
    super::device::route::project_ordered_read(&out)?;
    let config = super::device::read::Config::parse(name, &out, true)?;
    Spec::validated(Kind::Read(Box::new(config)), &out)
}
