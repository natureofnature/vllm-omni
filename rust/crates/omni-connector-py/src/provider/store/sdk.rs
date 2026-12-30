// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! The only Python imports in the store adapters are the vendor SDKs.
//! Select the SDK generation once at initialization, never by retrying a call.

use omni_connector_shm::transfer::{monotonic, Deadline};
use pyo3::exceptions::{PyModuleNotFoundError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict};

#[derive(PartialEq)]
pub(in crate::provider) enum Config {
    Mooncake {
        host: String,
        metadata: String,
        master: String,
        segment: u64,
        localbuf: u64,
        proto: String,
        rdma: String,
    },
    Yuanrong {
        host: String,
        port: u16,
        timeout_ms: u32,
        request_timeout_ms: Option<u32>,
    },
}

fn string(extra: &Bound<'_, PyDict>, key: &str, default: &str) -> PyResult<String> {
    let value = extra
        .get_item(key)?
        .map(|v| v.extract::<String>())
        .transpose()?
        .unwrap_or_else(|| default.to_owned());
    if value.contains('\0') || (value.trim().is_empty() && !default.is_empty()) {
        return Err(PyValueError::new_err(format!("invalid store {key}")));
    }
    Ok(value)
}

fn number(extra: &Bound<'_, PyDict>, key: &str, default: u64, max: u64) -> PyResult<u64> {
    let Some(value) = extra.get_item(key)? else {
        return Ok(default);
    };
    let n = if value.is_instance_of::<PyBool>() {
        None
    } else if let Ok(s) = value.extract::<&str>() {
        s.parse::<u64>().ok()
    } else {
        value.extract::<u64>().ok()
    };
    n.filter(|n| {
        *n <= max && (*n != 0 || matches!(key, "get_sub_timeout_ms" | "request_timeout_ms"))
    })
    .ok_or_else(|| PyValueError::new_err(format!("invalid store {key}")))
}

impl Config {
    pub(in crate::provider) fn mooncake(extra: &Bound<'_, PyDict>) -> PyResult<Self> {
        Ok(Self::Mooncake {
            host: string(extra, "host", "127.0.0.1")?,
            metadata: string(extra, "metadata_server", "http://127.0.0.1:8080/metadata")?,
            master: string(extra, "master", "127.0.0.1:50051")?,
            segment: number(extra, "segment", 512 << 20, i64::MAX as u64)?,
            localbuf: number(extra, "localbuf", 64 << 20, i64::MAX as u64)?,
            proto: string(extra, "proto", "tcp")?,
            rdma: string(extra, "rdma", "")?,
        })
    }

    pub(in crate::provider) fn yuanrong(extra: &Bound<'_, PyDict>) -> PyResult<Self> {
        Ok(Self::Yuanrong {
            host: string(extra, "host", "127.0.0.1")?,
            port: number(extra, "port", 35001, u16::MAX.into())? as u16,
            timeout_ms: number(extra, "get_sub_timeout_ms", 1000, i32::MAX as u64)? as u32,
            request_timeout_ms: if extra.contains("request_timeout_ms")? {
                Some(number(extra, "request_timeout_ms", 0, i32::MAX as u64)? as u32)
            } else {
                None
            },
        })
    }
}

fn sdk<'py>(
    py: Python<'py>,
    primary: &str,
    legacy: &str,
) -> PyResult<(Bound<'py, PyModule>, bool)> {
    match py.import(primary) {
        Ok(module) => Ok((module, true)),
        Err(error) if error.is_instance_of::<PyModuleNotFoundError>(py) => {
            // A broken dependency of an installed SDK is a startup error.
            let missing = error
                .value(py)
                .getattr("name")?
                .extract::<Option<String>>()?;
            if missing
                .is_some_and(|name| name == primary || primary.starts_with(&format!("{name}.")))
            {
                Ok((py.import(legacy)?, false))
            } else {
                Err(error)
            }
        }
        Err(error) => Err(error),
    }
}

pub(in crate::provider) struct Client {
    pub(super) config: Config,
    object: Py<PyAny>,
    write_mode: Py<PyAny>,
    modern: bool,
    close_attempted: bool,
}

fn require_methods(object: &Bound<'_, PyAny>, methods: &[&str]) -> PyResult<()> {
    for &method in methods {
        if !object.getattr(method)?.is_callable() {
            return Err(PyRuntimeError::new_err(format!(
                "store SDK requires callable {method}"
            )));
        }
    }
    Ok(())
}

impl Client {
    pub fn open(py: Python<'_>, config: Config) -> PyResult<Self> {
        let (object, write_mode, modern) = match &config {
            Config::Mooncake {
                host,
                metadata,
                master,
                segment,
                localbuf,
                proto,
                rdma,
            } => {
                let (module, modern) = sdk(py, "mooncake.store", "mooncake")?;
                let pin = module.getattr("ReplicateConfig")?.call0()?;
                pin.setattr(
                    "soft_pin_action",
                    module.getattr("SoftPinAction")?.getattr("ENABLE")?,
                )?;
                let object = module.getattr("MooncakeDistributedStore")?.call0()?;
                let setup = require_methods(&object, &["setup", "put", "get", "close"])
                    .and_then(|()| {
                        object.call_method1(
                            "setup",
                            (host, metadata, *segment, *localbuf, proto, rdma, master),
                        )
                    })
                    .and_then(|rc| {
                        if rc.eq(0)? {
                            Ok(())
                        } else {
                            Err(PyRuntimeError::new_err(format!(
                                "Mooncake setup failed: {rc}"
                            )))
                        }
                    });
                if let Err(error) = setup {
                    let _ = object.call_method0("close");
                    return Err(error);
                }
                (object, pin, modern)
            }
            Config::Yuanrong {
                host,
                port,
                request_timeout_ms,
                ..
            } => {
                let (module, modern) = sdk(py, "yr.datasystem.kv_client", "datasystem.kv_client")?;
                let mode = module
                    .getattr("WriteMode")?
                    .getattr("NONE_L2_CACHE_EVICT")?;
                let class = module.getattr("KVClient")?;
                let object = if let Some(ms) = request_timeout_ms {
                    if !modern {
                        return Err(PyValueError::new_err(
                            "request_timeout_ms requires yr.datasystem.kv_client",
                        ));
                    }
                    let kwargs = PyDict::new(py);
                    kwargs.set_item("req_timeout_ms", *ms)?;
                    class.call((host, *port), Some(&kwargs))?
                } else {
                    class.call1((host, *port))?
                };
                require_methods(&object, &["init", "set", "get"])?;
                object.call_method0("init")?;
                (object, mode, modern)
            }
        };
        Ok(Self {
            config,
            object: object.unbind(),
            write_mode: write_mode.unbind(),
            modern,
            close_attempted: false,
        })
    }

    /// The ordered host can report teardown failures. Drop remains a
    /// fallback for unwind and generic last-lease retirement.
    pub fn close(&mut self, py: Python<'_>) -> PyResult<()> {
        if self.mooncake() && !self.close_attempted {
            self.close_attempted = true;
            self.object.bind(py).call_method0("close")?;
        }
        Ok(())
    }

    pub fn mooncake(&self) -> bool {
        matches!(self.config, Config::Mooncake { .. })
    }

    pub fn key_wait_ms(&self) -> Option<u32> {
        match self.config {
            Config::Yuanrong { timeout_ms, .. } if self.modern => Some(timeout_ms),
            _ => None,
        }
    }

    pub fn put(&self, py: Python<'_>, key: &str, data: &[u8]) -> PyResult<()> {
        let bytes = PyBytes::new_with(py, data.len(), |dest| {
            dest.copy_from_slice(data);
            Ok(())
        })?;
        self.put_bytes(py, key, &bytes)
    }

    pub(super) fn put_bytes(
        &self,
        py: Python<'_>,
        key: &str,
        bytes: &Bound<'_, PyBytes>,
    ) -> PyResult<()> {
        let args = (key, bytes, self.write_mode.bind(py));
        if self.mooncake() {
            let rc = self.object.bind(py).call_method1("put", args)?;
            let success = if rc.is_instance_of::<PyBool>() {
                rc.extract::<bool>()?
            } else {
                rc.is_none() || rc.eq(0)?
            };
            if !success {
                return Err(PyRuntimeError::new_err(format!(
                    "Mooncake put failed: {rc}"
                )));
            }
        } else {
            self.object.bind(py).call_method1("set", args)?;
        }
        Ok(())
    }

    pub fn get<'py>(
        &self,
        py: Python<'py>,
        key: &str,
        end: Deadline,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let sdk = self.object.bind(py);
        let raw = match &self.config {
            Config::Mooncake { .. } => sdk.call_method1("get", (key,))?,
            Config::Yuanrong { timeout_ms, .. } => {
                let values = if self.modern {
                    match sdk.call_method1("get", (vec![key], false)) {
                        // Yuanrong 0.10.1 reports a key miss as a status in
                        // RuntimeError. Other RPC failures must stay errors.
                        Err(error)
                            if error.is_instance_of::<PyRuntimeError>(py)
                                && error
                                    .value(py)
                                    .str()?
                                    .to_str()?
                                    .starts_with("code: [Key not found],") =>
                        {
                            return Ok(None);
                        }
                        result => result?,
                    }
                } else {
                    let mut ms = *timeout_ms;
                    if let Some(end) = end {
                        ms = end.saturating_sub(monotonic()?).as_millis().min(ms.into()) as u32;
                    }
                    sdk.call_method1("get", (vec![key], false, ms))?
                };
                if values.is_none() || values.len()? == 0 {
                    return Ok(None);
                }
                if values.len()? != 1 {
                    return Err(pyo3::exceptions::PyTypeError::new_err(
                        "expected one Yuanrong frame for one key",
                    ));
                }
                values.get_item(0)?
            }
        };
        if raw.is_none()
            || (self.mooncake()
                && raw
                    .cast::<PyBytes>()
                    .is_ok_and(|bytes| bytes.as_bytes().is_empty()))
        {
            Ok(None)
        } else {
            Ok(Some(raw))
        }
    }

    pub fn health(&self, metrics: &Bound<'_, PyDict>) -> PyResult<()> {
        match &self.config {
            Config::Mooncake {
                host,
                metadata,
                master,
                ..
            } => {
                metrics.set_item("host", host)?;
                metrics.set_item("metadata_server", metadata)?;
                metrics.set_item("master", master)?;
                metrics.set_item("protocol", metrics.py().None())?;
                metrics.set_item("pool_device", metrics.py().None())?;
                metrics.set_item("pool_size", 0)
            }
            Config::Yuanrong { host, port, .. } => {
                metrics.set_item("host", host)?;
                metrics.set_item("port", port)
            }
        }
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        if self.mooncake() && !self.close_attempted {
            // Only the last SDK lease closes the client. At interpreter
            // shutdown PyO3 may already prohibit another attachment.
            Python::try_attach(|py| {
                // Dropping a temporary context manager can run during
                // propagation of __exit__'s thread-start exception.
                let pending = PyErr::take(py);
                let _ = self.close(py);
                if let Some(error) = pending {
                    error.restore(py);
                }
            });
        }
    }
}
