// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Strict one-way profile for an explicitly configured accelerator pair.
//! No process-global device or network settings are modified.
use omni_connector_runtime::control::{
    read::{Credential, EdgeKey},
    transfer::PAGE,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict};
use std::{net::Ipv4Addr, time::Duration};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Backend {
    Yuanrong,
    Mori,
}

#[derive(Clone, PartialEq)]
pub(crate) struct Config {
    pub(super) backend: Backend,
    pub(super) sender: bool,
    pub(super) host: String,
    pub(super) origin: String,
    pub(super) port: u16,
    pub(super) device: usize,
    pub(super) binary: String,
    pub(super) mori_libraries: Option<[String; 2]>,
    pub(in crate::provider) xgmi_hip: Option<String>,
    pub(super) version: String,
    scope: Option<String>,
    pub(super) source: u32,
    pub(super) target: u32,
    pub(super) size: usize,
    pub(super) slots: usize,
    pub(super) timeout: Duration,
    pub(super) control: Duration,
    pub(super) shutdown_grace: Duration,
    pub(super) ttl: Duration,
    key_env: String,
}

pub(super) const YR_HASH: &str = "408357101bc4ec818e2e8497f178cdd1d04fc553309bc5328bda9e43d245f6f2";

fn field(extra: &Bound<'_, PyDict>, name: &str) -> PyResult<String> {
    extra
        .get_item(name)?
        .and_then(|v| v.extract::<String>().ok())
        .filter(|s| !s.trim().is_empty() && s.len() <= 255 && !s.contains('\0'))
        .ok_or_else(|| PyValueError::new_err(format!("expected native READ {name}")))
}

fn number(extra: &Bound<'_, PyDict>, name: &str, default: usize, max: usize) -> PyResult<usize> {
    match extra.get_item(name)? {
        None if default > 0 => Ok(default),
        Some(v) if !v.is_instance_of::<PyBool>() => {
            let value = v
                .extract::<usize>()
                .ok()
                .or_else(|| v.extract::<&str>().ok()?.parse().ok());
            value
                .filter(|n| *n <= max)
                .ok_or_else(|| PyValueError::new_err(format!("invalid native READ {name}")))
        }
        _ => Err(PyValueError::new_err(format!(
            "expected native READ {name}"
        ))),
    }
}
fn host(extra: &Bound<'_, PyDict>, name: &str) -> PyResult<String> {
    let raw = field(extra, name)?;
    let address = raw
        .parse::<Ipv4Addr>()
        .map_err(|_| PyValueError::new_err("native READ requires concrete IPv4 contacts"))?;
    if address.is_multicast() || address.is_unspecified() || address.is_broadcast() {
        return Err(PyValueError::new_err(
            "native READ requires a unicast address",
        ));
    }
    Ok(address.to_string())
}

impl Config {
    pub(in crate::provider) fn project(extra: &Bound<'_, PyDict>, port: u16) -> PyResult<()> {
        if extra.contains("sender_host")?
            || extra.contains("sender_zmq_port")?
            || !extra.contains("stage_id")?
        {
            return Err(PyValueError::new_err(
                "device READ requires one shared edge declaration",
            ));
        }
        let origin = host(extra, "host")?;
        let destination = host(extra, "receiver_host")?;
        if extra.contains("backend_type")?
            && field(extra, "backend_type")? == "xgmi"
            && (origin != "127.0.0.1" || destination != "127.0.0.1")
        {
            return Err(PyValueError::new_err(
                "XGMI requires local loopback contacts",
            ));
        }
        extra.del_item("receiver_host")?;
        match field(extra, "role")?.as_str() {
            "sender" => extra.set_item("zmq_port", port)?,
            "receiver" => {
                extra.del_item("zmq_port")?;
                extra.set_item("host", destination)?;
                extra.set_item("sender_host", origin)?;
                extra.set_item("sender_zmq_port", port)?;
            }
            _ => {
                return Err(PyValueError::new_err(
                    "invalid projected device READ direction",
                ))
            }
        }
        Ok(())
    }

    // This profile makes memory lifetime and network contacts explicit.
    // A typo in a timeout, credential or device field must not select a default.
    fn validate_options(
        extra: &Bound<'_, PyDict>,
        backend: Backend,
        ordered: bool,
        xgmi: bool,
    ) -> PyResult<()> {
        for (name, _) in extra.iter() {
            let allowed = match name.extract::<&str>()? {
                "implementation"
                | "experimental_read"
                | "role"
                | "stage_id"
                | "from_stage"
                | "to_stage"
                | "host"
                | "zmq_port"
                | "sender_host"
                | "sender_zmq_port"
                | "protocol"
                | "backend_type"
                | "memory_pool_device"
                | "memory_pool_size"
                | "max_pending_transfers"
                | "transfer_timeout_ms"
                | "control_timeout_ms"
                | "shutdown_grace_ms"
                | "control_key_env"
                | "wakeup_scope"
                | "sdk_sha256" => true,
                "buffer_ttl_seconds" => !ordered,
                "sdk_hip_sha256" | "xgmi_num_streams" | "xgmi_num_events" => xgmi,
                "delivery_timeout_s"
                | "max_send_retries"
                | "rust_send_slots"
                | "rust_recv_slots"
                | "codec_chunk_frames"
                | "codec_left_context_frames" => ordered,
                "sdk_version" | "sdk_application_sha256" | "sdk_io_sha256" => {
                    backend == Backend::Mori
                }
                _ => false,
            };
            if !allowed {
                return Err(PyValueError::new_err("unknown native READ option"));
            }
        }
        Ok(())
    }

    pub(crate) fn parse(name: &str, extra: &Bound<'_, PyDict>, ordered: bool) -> PyResult<Self> {
        let backend = match name {
            "YuanrongTransferEngineConnector" => Backend::Yuanrong,
            "MoriTransferEngineConnector" => Backend::Mori,
            _ => return Err(PyValueError::new_err("unknown native READ backend")),
        };
        if !extra
            .get_item("experimental_read")?
            .is_some_and(|v| v.is_instance_of::<PyBool>() && v.is_truthy().unwrap_or(false))
        {
            return Err(PyValueError::new_err(
                "device READ requires explicit experimental_read=True",
            ));
        }
        let sender = match field(extra, "role")?.as_str() {
            "sender" => true,
            "receiver" => false,
            _ => {
                return Err(PyValueError::new_err(
                    "native READ requires one explicit direction",
                ))
            }
        };
        let xgmi = ordered
            && backend == Backend::Mori
            && extra.contains("backend_type")?
            && field(extra, "backend_type")? == "xgmi";
        Self::validate_options(extra, backend, ordered, xgmi)?;
        let local = host(extra, "host")?;
        let (origin, port) = if sender {
            if extra.contains("sender_host")? || extra.contains("sender_zmq_port")? {
                return Err(PyValueError::new_err(
                    "READ sender cannot select another sender",
                ));
            }
            (local.clone(), number(extra, "zmq_port", 0, 65535)?)
        } else {
            if extra.contains("zmq_port")? {
                return Err(PyValueError::new_err(
                    "READ receiver must not open a listener",
                ));
            }
            (
                host(extra, "sender_host")?,
                number(extra, "sender_zmq_port", 0, 65535)?,
            )
        };
        let source = number(extra, "from_stage", 0, u32::MAX as usize)? as u32;
        let target = number(extra, "to_stage", 0, u32::MAX as usize)? as u32;
        if source == target
            || port == 0
            || (extra.contains("stage_id")?
                && number(extra, "stage_id", 0, u32::MAX as usize)? as u32
                    != if sender { source } else { target })
        {
            return Err(PyValueError::new_err("invalid native READ edge or contact"));
        }
        let (protocol, kind) = match backend {
            Backend::Yuanrong => ("ascend", "npu"),
            Backend::Mori if xgmi => ("xgmi", "cuda"),
            Backend::Mori => ("rdma", "cuda"),
        };
        let label = field(extra, "memory_pool_device")?;
        let device = label
            .strip_prefix(&format!("{kind}:"))
            .and_then(|v| v.parse::<u16>().ok())
            .ok_or_else(|| PyValueError::new_err("native READ requires an explicit device index"))?
            as usize;
        if field(extra, "protocol")? != protocol
            || (extra.contains("backend_type")? && field(extra, "backend_type")? != protocol)
        {
            return Err(PyValueError::new_err(
                "unsupported device READ transport options",
            ));
        }
        let binary = if backend == Backend::Yuanrong && !extra.contains("sdk_sha256")? {
            YR_HASH.to_owned()
        } else {
            field(extra, "sdk_sha256")?
        };
        if binary.len() != 64
            || !binary.bytes().all(|b| b.is_ascii_hexdigit())
            || (backend == Backend::Yuanrong && binary != YR_HASH)
        {
            return Err(PyValueError::new_err(
                "native READ requires an exact SDK binary SHA-256",
            ));
        }
        let size = number(
            extra,
            "memory_pool_size",
            64 << 20,
            isize::MAX as usize - PAGE,
        )?;
        let xgmi_hip = if xgmi {
            let hip = field(extra, "sdk_hip_sha256")?;
            if !cfg!(target_os = "linux")
                || hip.len() != 64
                || !hip.bytes().all(|b| b.is_ascii_hexdigit())
                || label != "cuda:0"
                || size <= 10 << 20
                || !size.is_multiple_of(2 << 20)
                || origin != "127.0.0.1"
                || local != "127.0.0.1"
                || number(extra, "xgmi_num_streams", 64, 64)? != 64
                || number(extra, "xgmi_num_events", 64, 64)? != 64
                || source > 1
                || target != source + 1
            {
                return Err(PyValueError::new_err(
                    "invalid supervised XGMI device profile",
                ));
            }
            Some(hip)
        } else {
            None
        };
        let (mori_libraries, version) = if backend == Backend::Mori {
            let libs = [
                field(extra, "sdk_application_sha256")?,
                field(extra, "sdk_io_sha256")?,
            ];
            let version = field(extra, "sdk_version")?;
            if libs
                .iter()
                .any(|s| s.len() != 64 || !s.bytes().all(|b| b.is_ascii_hexdigit()))
                || version == "unknown"
            {
                return Err(PyValueError::new_err(
                    "MoRI requires pinned libraries and version",
                ));
            }
            (Some(libs), version)
        } else {
            (None, "0.10.1".to_owned())
        };
        let slots = number(extra, "max_pending_transfers", 64, 65536)?;
        let millis = |name, default| -> PyResult<Duration> {
            Ok(Duration::from_millis(
                number(extra, name, default, 3600000)? as u64,
            ))
        };
        let timeout = millis("transfer_timeout_ms", 30_000)?;
        let control = millis("control_timeout_ms", 250)?;
        let shutdown_grace =
            Duration::from_millis(number(extra, "shutdown_grace_ms", 5_000, 30_000)? as u64);
        let ttl = Duration::from_secs(
            number(extra, "buffer_ttl_seconds", 300, u32::MAX as usize)? as u64
        );
        if size < 2 * PAGE
            || !size.is_multiple_of(PAGE)
            || slots == 0
            || timeout.is_zero()
            || control.is_zero()
            || shutdown_grace.is_zero()
            || ttl.is_zero()
        {
            return Err(PyValueError::new_err(
                "invalid READ pool capacity or time budget",
            ));
        }
        Ok(Self {
            backend,
            sender,
            host: local,
            origin,
            port: port as u16,
            device,
            binary,
            mori_libraries,
            xgmi_hip,
            version,
            // Ordered authentication binds the worker's authoritative
            // scope via the shared identity. Its per-edge spec omits it.
            scope: (!ordered)
                .then(|| field(extra, "wakeup_scope"))
                .transpose()?,
            source,
            target,
            size,
            slots,
            timeout,
            control,
            shutdown_grace,
            ttl,
            key_env: field(extra, "control_key_env")?,
        })
    }

    pub(super) fn torch_device(&self) -> &'static str {
        match self.backend {
            Backend::Yuanrong => "npu",
            Backend::Mori => "cuda",
        }
    }

    pub(in crate::provider) fn key(&self) -> PyResult<EdgeKey> {
        Ok(EdgeKey::from_env(&self.key_env)?)
    }

    pub(in crate::provider) fn same_edge(&self, other: &Self) -> bool {
        // The shared declaration includes both hosts. Each role projects
        // the corresponding local one before comparison.
        let mut same_role = self.clone();
        same_role.sender = other.sender;
        same_role.host.clone_from(&other.host);
        same_role == *other
    }

    pub(in crate::provider) fn pairing(&self, other: &Self) -> PyResult<()> {
        if self.backend != other.backend
            || self.binary != other.binary
            || self.version != other.version
            || self.mori_libraries != other.mori_libraries
            || self.xgmi_hip != other.xgmi_hip
            || self.key_env == other.key_env
            || (self.origin == other.origin && self.port == other.port)
        {
            return Err(PyValueError::new_err(
                "ordered READ requires independent contacts and credentials on one SDK profile",
            ));
        }
        Ok(())
    }

    pub(in crate::provider) fn settings(&self) -> impl serde::Serialize + '_ {
        (
            (&self.origin, self.port, self.device, self.torch_device()),
            (&self.version, &self.binary, &self.mori_libraries),
            (
                self.size,
                self.slots,
                self.timeout,
                self.control,
                self.shutdown_grace,
            ),
        )
    }

    pub(super) fn auth(&self) -> PyResult<Credential> {
        Ok(Credential::from_env(
            &self.key_env,
            &[
                self.scope
                    .as_deref()
                    .ok_or_else(|| PyValueError::new_err("missing direct READ scope"))?
                    .as_bytes(),
                &self.source.to_be_bytes(),
                &self.target.to_be_bytes(),
                self.origin.as_bytes(),
                &self.port.to_be_bytes(),
                self.torch_device().as_bytes(),
                self.binary.as_bytes(),
                self.version.as_bytes(),
                self.mori_libraries
                    .as_ref()
                    .map_or(&[][..], |a| a[0].as_bytes()),
                self.mori_libraries
                    .as_ref()
                    .map_or(&[][..], |a| a[1].as_bytes()),
            ],
        )?)
    }
}
