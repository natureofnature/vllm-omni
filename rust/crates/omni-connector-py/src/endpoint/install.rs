// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Only the connector → model handoff. The model still owns its dictionaries,
//! preprocess updates and gather. A row is popped once, then prepared outside
//! the receiver lock. A failed row aborts the step, never a retry of that input.

use super::{lock, Endpoint};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyInt, PyList, PyModule, PyTuple};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

#[derive(Default)]
pub(super) struct Installs {
    batches: AtomicU64,
    popped: AtomicU64,
    installed: AtomicU64,
    spans: AtomicU64,
    errors: AtomicU64,
}

struct Installing<'a>(&'a Endpoint);

impl Drop for Installing<'_> {
    fn drop(&mut self) {
        lock(&self.0.registry).installing = None;
    }
}

impl Installs {
    pub(super) fn counts(&self) -> HashMap<&'static str, u64> {
        HashMap::from([
            ("batches", self.batches.load(Relaxed)),
            ("popped", self.popped.load(Relaxed)),
            ("installed", self.installed.load(Relaxed)),
            ("spans", self.spans.load(Relaxed)),
            ("errors", self.errors.load(Relaxed)),
        ])
    }

    pub(super) fn batch<'py>(
        &self,
        endpoint: &Endpoint,
        rows: Vec<(String, usize)>,
        indices: &Bound<'py, PyDict>,
        buffers: &Bound<'py, PyList>,
        gpu_keys: &Bound<'py, PyAny>,
    ) -> PyResult<()> {
        self.batches.fetch_add(1, Relaxed);
        let result = self.install(endpoint, rows, indices, buffers, gpu_keys);
        if result.is_err() {
            self.errors.fetch_add(1, Relaxed);
        }
        result
    }

    fn install<'py>(
        &self,
        endpoint: &Endpoint,
        rows: Vec<(String, usize)>,
        indices: &Bound<'py, PyDict>,
        buffers: &Bound<'py, PyList>,
        gpu_keys: &Bound<'py, PyAny>,
    ) -> PyResult<()> {
        let py = buffers.py();
        // A Torch call for an earlier row can release the GIL. Pin ownership
        // for this schedule, without pre-consuming any of its later rows.
        let epochs: Vec<_> = {
            let mut state = lock(&endpoint.registry);
            if state.closed {
                return Err(PyRuntimeError::new_err("rust_full endpoint is closed"));
            }
            if state.installing.is_some() {
                return Err(PyRuntimeError::new_err(
                    "reentrant model buffer installation",
                ));
            }
            state.installing = Some(rows.iter().map(|(req, _)| req.clone()).collect());
            rows.iter()
                .map(|(req, _)| {
                    state
                        .current
                        .get(req)
                        .filter(|a| !a.cancelled)
                        .map(|a| a.epoch)
                })
                .collect()
        };
        let _installing = Installing(endpoint);
        let slots = rows
            .iter()
            .map(|(_, i)| buffers.get_item(*i))
            .collect::<PyResult<Vec<_>>>()?;
        let torch = py.import("torch")?;
        let placement = Placement {
            tensor: torch.getattr("Tensor")?,
            torch,
            gpu_keys,
        };
        for (((req, idx), slot), epoch) in rows.into_iter().zip(slots).zip(epochs) {
            let Some(epoch) = epoch else { continue };
            let dest = slot.cast::<PyDict>()?;
            let stale =
                || PyRuntimeError::new_err(format!("stale model buffer installation for {req}"));
            let index = indices.get_item(&req)?.ok_or_else(stale)?;
            if index.extract::<usize>()? != idx {
                return Err(stale());
            }
            // Check identity only (plain dict/list reads). No tensor methods or
            // user setters under the receive lock, even when the lock was busy.
            let validate = || {
                let same_slot = indices.get_item(&req)?.is_some_and(|v| v.is(&index))
                    && buffers.get_item(idx)?.is(dest);
                let status = {
                    let state = lock(&endpoint.registry);
                    let current = state.current.get(&req);
                    let unchanged = !state.closed
                        && state
                            .installing
                            .as_ref()
                            .is_some_and(|names| names.contains(&req))
                        && current.is_none_or(|a| a.epoch == epoch);
                    unchanged.then(|| current.is_some_and(|a| !a.cancelled))
                };
                status.filter(|_| same_slot).ok_or_else(stale)
            };
            let Some(payload) = endpoint.take_payload(py, &req, validate)? else {
                continue;
            };
            self.popped.fetch_add(1, Relaxed);
            let payload = payload.bind(py);
            if payload.is_empty() {
                continue;
            }

            let mut row = Row::new(dest)?;
            let span = row.prepare(&placement, payload)?;
            // Cancellation wins before pop. Once the handoff was consumed,
            // finish the scheduled row unless it or its slot was replaced.
            row.commit(|| validate().map(drop))?;
            self.installed.fetch_add(1, Relaxed);
            if span {
                self.spans.fetch_add(1, Relaxed);
            }
        }
        Ok(())
    }
}

struct Placement<'a, 'py> {
    tensor: Bound<'py, PyAny>,
    torch: Bound<'py, PyModule>,
    gpu_keys: &'a Bound<'py, PyAny>,
}

impl<'py> Placement<'_, 'py> {
    /// The connector never grants the model an owned CUDA tensor. Snapshot
    /// resident values, but allow contiguous CPU tensors to share storage.
    fn store(
        &self,
        dest: &Bound<'py, PyDict>,
        section: Option<&Bound<'py, PyAny>>,
        key: &Bound<'py, PyAny>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<()> {
        let tensor = |t: &Bound<'py, PyAny>| {
            let resident = !self.gpu_keys.is_none()
                && match section {
                    Some(group) => self.gpu_keys.contains((group, key))?,
                    None => self.gpu_keys.contains(key)?,
                };
            let detached = t.call_method0("detach")?;
            if resident {
                detached.call_method0("clone")
            } else {
                detached.call_method0("cpu")?.call_method0("contiguous")
            }
        };
        if value.is_instance(&self.tensor)? {
            dest.set_item(key, tensor(value)?)
        } else if let Ok(items) = value.cast::<PyList>() {
            let result = PyList::empty(value.py());
            for item in items {
                result.append(if item.is_instance(&self.tensor)? {
                    tensor(&item)?
                } else {
                    item
                })?;
            }
            dest.set_item(key, result)
        } else {
            dest.set_item(key, value)
        }
    }

    // The receiver reconciles unread chunks; the model can independently
    // retain an unacknowledged delta. This second merge must reject gaps.
    fn span(&self, data: &Bound<'py, PyDict>) -> PyResult<Option<Span<'py>>> {
        let (Some(tensor), Some(start), Some(end)) = (
            data.get_item("decode")?,
            data.get_item("decode_token_start")?,
            data.get_item("decode_token_end")?,
        ) else {
            return Ok(None);
        };
        if !tensor.is_instance(&self.tensor)?
            || !start.is_instance_of::<PyInt>()
            || !end.is_instance_of::<PyInt>()
            || start.lt(0)?
            || end.lt(&start)?
            || !end.sub(&start)?.eq(tensor.getattr("shape")?.get_item(0)?)?
        {
            return Ok(None);
        }
        Ok(Some(Span { tensor, start, end }))
    }

    fn reconcile(
        &self,
        group: &Bound<'py, PyAny>,
        dest: &Bound<'py, PyDict>,
        data: &Bound<'py, PyDict>,
    ) -> PyResult<bool> {
        let Some(key) = data.get_item("decode")? else {
            return Ok(false);
        };
        if !key.is_instance(&self.tensor)?
            || !(data.contains("decode_token_start")? || data.contains("decode_token_end")?)
        {
            return Ok(false);
        }
        let mut next = self.span(data)?.ok_or_else(|| {
            PyRuntimeError::new_err("Incoming Thinker decode delta has an invalid absolute span")
        })?;
        if let Some(old) = self.span(dest)? {
            next = old.merge(next, &self.torch)?;
        }
        let decode = pyo3::types::PyString::intern(data.py(), "decode");
        self.store(dest, Some(group), decode.as_any(), &next.tensor)?;
        dest.set_item("decode_token_start", next.start)?;
        dest.set_item("decode_token_end", next.end)?;
        Ok(true)
    }
}

struct Span<'py> {
    tensor: Bound<'py, PyAny>,
    start: Bound<'py, PyAny>,
    end: Bound<'py, PyAny>,
}

impl<'py> Span<'py> {
    fn merge(self, mut incoming: Self, torch: &Bound<'py, PyModule>) -> PyResult<Self> {
        let device = self.tensor.getattr("device")?;
        let dtype = self.tensor.getattr("dtype")?;
        if incoming.tensor.getattr("device")?.ne(&device)?
            || incoming.tensor.getattr("dtype")?.ne(&dtype)?
        {
            let kwargs = PyDict::new(torch.py());
            kwargs.set_item("device", device)?;
            kwargs.set_item("dtype", dtype)?;
            incoming.tensor = incoming.tensor.call_method("to", (), Some(&kwargs))?;
        }
        if incoming.start.gt(&self.end)? {
            return Err(PyRuntimeError::new_err(format!(
                "Non-contiguous pending Thinker decode spans in model buffer: existing=[{}, {}) incoming=[{}, {})",
                self.start, self.end, incoming.start, incoming.end
            )));
        }
        if incoming.start.eq(&self.end)? {
            if self.start.eq(&self.end)? {
                return Ok(incoming);
            }
        } else {
            if incoming.end.le(&self.end)? {
                return Ok(self);
            }
            incoming.tensor = incoming.tensor.call_method1(
                "narrow",
                (
                    0,
                    self.end.sub(&incoming.start)?,
                    incoming.end.sub(&self.end)?,
                ),
            )?;
        }
        let inputs = PyList::new(torch.py(), [self.tensor, incoming.tensor])?;
        let tensor = torch.call_method1("cat", (inputs,))?;
        Ok(Self {
            tensor,
            start: self.start,
            end: incoming.end,
        })
    }
}

/// Keep the original references alive through commit and any rollback.
/// A private shallow copy per touched dict preserves shared section identity.
struct Edit<'py> {
    target: Bound<'py, PyDict>,
    before: Bound<'py, PyDict>,
    after: Bound<'py, PyDict>,
}

impl<'py> Edit<'py> {
    fn new(target: &Bound<'py, PyDict>) -> PyResult<Self> {
        Ok(Self {
            target: target.clone(),
            before: target.copy()?,
            after: target.copy()?,
        })
    }

    fn unchanged(&self) -> PyResult<bool> {
        if self.target.len() != self.before.len() {
            return Ok(false);
        }
        for (k, v) in &self.before {
            if !self
                .target
                .get_item(k)?
                .is_some_and(|current| current.is(&v))
            {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

struct Row<'py>(Vec<Edit<'py>>);

impl<'py> Row<'py> {
    fn new(root: &Bound<'py, PyDict>) -> PyResult<Self> {
        Ok(Self(vec![Edit::new(root)?]))
    }

    fn section(&mut self, group: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
        let root = &self.0[0].after;
        let target = match root
            .get_item(group)?
            .and_then(|v| v.cast_into::<PyDict>().ok())
        {
            Some(existing) => existing,
            None => {
                let new = PyDict::new(root.py());
                root.set_item(group, &new)?;
                new
            }
        };
        if let Some(alias) = self.0.iter().find(|e| e.target.is(&target)) {
            return Ok(alias.after.clone());
        }
        let edit = Edit::new(&target)?;
        let section = edit.after.clone();
        self.0.push(edit);
        Ok(section)
    }

    fn prepare(
        &mut self,
        placement: &Placement<'_, 'py>,
        payload: &Bound<'py, PyDict>,
    ) -> PyResult<bool> {
        let mut span = false;
        for (key, value) in payload.copy()? {
            if let Ok(pair) = key.cast::<PyTuple>() {
                if pair.len() == 2 {
                    let group = pair.get_item(0)?;
                    let dest = self.section(&group)?;
                    placement.store(&dest, Some(&group), &pair.get_item(1)?, &value)?;
                    continue;
                }
            }
            if let Ok(nested) = value.cast::<PyDict>() {
                let dest = self.section(&key)?;
                let nested = nested.copy()?;
                let merged = key.eq("embed")? && placement.reconcile(&key, &dest, &nested)?;
                span |= merged;
                for (qualifier, item) in nested {
                    if merged
                        && matches!(
                            qualifier.extract::<&str>(),
                            Ok("decode" | "decode_token_start" | "decode_token_end")
                        )
                    {
                        continue;
                    }
                    placement.store(&dest, Some(&key), &qualifier, &item)?;
                }
            } else {
                placement.store(&self.0[0].after, None, &key, &value)?;
            }
        }
        Ok(span)
    }

    // Unlike incremental Python model-local updates, a connector row either
    // reaches the model as a whole or leaves its resident state unchanged.
    fn commit(self, validate: impl Fn() -> PyResult<()>) -> PyResult<()> {
        for edit in &self.0 {
            if !edit.unchanged()? {
                return Err(PyRuntimeError::new_err(
                    "model buffer changed during installation",
                ));
            }
        }
        validate()?;
        let write = || {
            for edit in self.0.iter().rev() {
                edit.target.update(edit.after.as_mapping())?;
            }
            // Cancellation can be initiated by a detached native producer.
            validate()
        };
        if let Err(error) = write() {
            for edit in &self.0 {
                edit.target.clear();
                edit.target.update(edit.before.as_mapping())?;
            }
            return Err(error);
        }
        Ok(())
    }
}
