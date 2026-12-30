// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! This module is the complete Python SDK boundary. All calls are made by
//! one registered host thread. No torch operations or database locks occur
//! here. An unfinished registration cannot disappear through a Rust drop.

use super::super::Buffers;
use super::config::Config;
use super::regions::{Group, Read};
use omni_connector_runtime::control::{identifier, Charge};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

pub(super) struct Agent {
    sdk: Py<PyAny>,
    backends: Vec<String>,
}

impl Agent {
    pub fn open(py: Python<'_>, cfg: &Config, primary: bool) -> PyResult<Self> {
        let api = py.import("vllm.distributed.nixl_utils")?;
        let wrapper = api.getattr("NixlWrapper")?;
        if wrapper.is_none() {
            return Err(PyRuntimeError::new_err(
                "NIXL is unavailable. Install nixl or rixl for this platform",
            ));
        }
        let factory = api.getattr("nixl_agent_config")?;
        let options = if factory.is_none() {
            py.None().into_bound(py)
        } else {
            let module = py.import(factory.getattr("__module__")?.extract::<String>()?)?;
            let sync = if module.hasattr("nixl_thread_sync_t")? {
                module.getattr("nixl_thread_sync_t")?
            } else {
                py.import("nixl")?.getattr("nixl_thread_sync_t")?
            };
            let kw = PyDict::new(py);
            kw.set_item("sync_mode", sync.getattr("NIXL_THREAD_SYNC_STRICT")?)?;
            kw.set_item("capture_telemetry", false)?;
            if cfg.backends.iter().all(|b| b == "UCX") {
                kw.set_item("num_threads", cfg.threads)?;
            } else {
                kw.set_item("backends", &cfg.backends)?;
            }
            factory.call((), Some(&kw))?
        };
        let name = if primary {
            cfg.agent_id()?
        } else {
            identifier()?
        };
        let sdk = wrapper.call1((name, options))?.unbind();
        Ok(Self {
            sdk,
            backends: cfg.backends.clone(),
        })
    }

    pub fn metadata(&self, py: Python<'_>) -> PyResult<Py<PyBytes>> {
        Ok(self
            .sdk
            .bind(py)
            .call_method0("get_agent_metadata")?
            .cast_into::<PyBytes>()?
            .unbind())
    }
}

struct Handle {
    value: Py<PyAny>,
    submitted: bool,
    done: bool,
}

struct Registered {
    sdk: Py<PyAny>,
    charge: Option<Charge>,
    buffers: Buffers,
    registrations: Vec<Py<PyAny>>,
    lists: Vec<Py<PyAny>>,
    handles: Vec<Handle>,
    metadata: Option<Py<PyBytes>>,
    remote: Option<Py<PyAny>>,
}

pub(super) struct Owner(Option<Box<Registered>>);

impl Drop for Owner {
    fn drop(&mut self) {
        // A polling or release failure, host panic or interpreter shutdown
        // is not proof of quiescence. Keep every reference and its charge.
        if let Some(mut unresolved) = self.0.take() {
            unresolved.buffers.reservation.retain();
            std::mem::forget(unresolved);
        }
    }
}

impl Owner {
    pub fn retain(&mut self) {
        self.inner().buffers.reservation.retain();
    }

    pub fn new(py: Python<'_>, agent: &Agent, buffers: Buffers, charge: Option<Charge>) -> Self {
        Self(Some(Box::new(Registered {
            sdk: agent.sdk.clone_ref(py),
            buffers,
            charge,
            remote: None,
            metadata: None,
            registrations: Vec::new(),
            lists: Vec::new(),
            handles: Vec::new(),
        })))
    }

    fn inner(&mut self) -> &mut Registered {
        self.0
            .as_deref_mut()
            .expect("registered owner not yet released")
    }

    pub fn charge(&mut self) -> &mut Charge {
        self.inner()
            .charge
            .as_mut()
            .expect("publisher has a charge")
    }

    pub fn register(&mut self, py: Python<'_>, agent: &Agent, group: &Group) -> PyResult<()> {
        let sdk = agent.sdk.bind(py);
        let descs = sdk.call_method1("get_reg_descs", (group.registration(), &group.memory))?;
        let options = PyDict::new(py);
        options.set_item("backends", &agent.backends)?;
        // Record the descriptor before invoking an SDK call which can throw
        // after a partial registration. The allocation belongs only to us.
        self.inner().registrations.push(descs.clone().unbind());
        sdk.call_method("register_memory", (descs,), Some(&options))?;
        Ok(())
    }

    pub fn start(
        &mut self,
        py: Python<'_>,
        agent: &Agent,
        metadata: Py<PyBytes>,
        reads: Vec<Read>,
        mut dispatch: impl FnMut() -> PyResult<()>,
    ) -> PyResult<()> {
        if reads.is_empty() {
            return Ok(());
        }
        let sdk = agent.sdk.bind(py);
        self.inner().metadata = Some(metadata.clone_ref(py));
        let name = sdk.call_method1("add_remote_agent", (&metadata,))?;
        self.inner().remote = Some(name.clone().unbind());
        for read in reads {
            self.register(py, agent, &read.local)?;
            let indices: Vec<usize> = (0..read.remote.len()).collect();
            let remote = sdk.call_method1("get_xfer_descs", (read.remote, read.remote_memory))?;
            let local =
                sdk.call_method1("get_xfer_descs", (read.local.regions, read.local.memory))?;
            let remote_list = sdk.call_method1("prep_xfer_dlist", (&name, remote))?;
            self.inner().lists.push(remote_list.clone().unbind());
            let local_list = sdk.call_method1("prep_xfer_dlist", ("NIXL_INIT_AGENT", local))?;
            self.inner().lists.push(local_list.clone().unbind());
            let handle = sdk.call_method1(
                "make_prepped_xfer",
                ("READ", local_list, &indices, remote_list, &indices),
            )?;
            self.inner().handles.push(Handle {
                value: handle.clone().unbind(),
                submitted: false,
                done: false,
            });
            // Descriptor preparation can block, release the GIL or call
            // back into the endpoint. Linearize each DMA independently.
            let transfer = sdk.getattr("transfer")?;
            dispatch()?;
            self.inner()
                .handles
                .last_mut()
                .expect("prepared handle")
                .submitted = true;
            let state = transfer.call1((handle,))?;
            if state.eq("ERR")? {
                return Err(PyRuntimeError::new_err("NIXL READ dispatch failed"));
            }
        }
        Ok(())
    }

    pub fn poll(&mut self, py: Python<'_>) -> PyResult<bool> {
        let inner = self.inner();
        let mut complete = true;
        let mut fault = None;
        for handle in inner.handles.iter_mut().filter(|h| h.submitted && !h.done) {
            let result = inner
                .sdk
                .bind(py)
                .call_method1("check_xfer_state", (&handle.value,))
                .and_then(|value| value.extract::<String>());
            match result.as_deref() {
                Ok("DONE") => handle.done = true,
                Ok("PROC") => complete = false,
                Ok(_) => {
                    fault = Some(PyRuntimeError::new_err(
                        "NIXL READ failed without proof of quiescence",
                    ))
                }
                Err(_) => fault = result.err(),
            }
        }
        match fault {
            Some(err) => Err(err),
            None => Ok(complete),
        }
    }

    /// Consume once. A release throwing after success must never result in
    /// a second release of a handle that the SDK might already have reused.
    pub fn release(mut self, py: Python<'_>) -> PyResult<Buffers> {
        let inner = self.inner();
        if inner
            .handles
            .iter()
            .any(|handle| handle.submitted && !handle.done)
        {
            return Err(PyRuntimeError::new_err("NIXL READ is still active"));
        }
        let sdk = inner.sdk.bind(py);
        while let Some(handle) = inner.handles.last() {
            sdk.call_method1("release_xfer_handle", (&handle.value,))?;
            inner.handles.pop();
        }
        while let Some(list) = inner.lists.last() {
            sdk.call_method1("release_dlist_handle", (list,))?;
            inner.lists.pop();
        }
        if let Some(name) = &inner.remote {
            sdk.call_method1("remove_remote_agent", (name,))?;
            inner.remote = None;
        } else if inner.metadata.is_some() {
            return Err(PyRuntimeError::new_err("uncertain NIXL remote setup"));
        }
        while let Some(desc) = inner.registrations.last() {
            sdk.call_method1("deregister_memory", (desc,))?;
            inner.registrations.pop();
        }
        Ok(self.0.take().expect("release exactly once").buffers)
    }
}
