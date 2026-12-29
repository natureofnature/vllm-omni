// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt};
use std::num::NonZeroU32;
use std::time::Duration;

pub(super) struct Config {
    pub stage: u32,
    pub scope: String,
    pub atomic: bool,
    pub streaming: bool,
    pub send_slots: usize,
    pub recv_slots: usize,
    pub attempts: NonZeroU32,
    pub delivery: Duration,
    pub input_wait: Option<Duration>,
}

impl Config {
    pub fn parse(
        stage: u32,
        streaming: bool,
        extra: &Bound<'_, PyDict>,
        max_active: usize,
        input_wait_s: f64,
    ) -> PyResult<Self> {
        if stage == u32::MAX || max_active == 0 {
            return Err(PyValueError::new_err("invalid stage or max_active"));
        }
        let py = extra.py();
        let scope = extra
            .get_item("wakeup_scope")?
            .and_then(|value| value.extract::<String>().ok())
            .filter(|scope| !scope.trim().is_empty())
            .ok_or_else(|| PyValueError::new_err("rust_full requires a nonempty wakeup_scope"))?;
        let atomic = extra
            .get_item("atomic_chunk_shm")?
            .map(|v| v.extract::<bool>())
            .transpose()?
            .unwrap_or(false);
        let integer = |name: &'static str, default: usize| -> PyResult<usize> {
            let Some(value) = extra.get_item(name)? else {
                return Ok(default);
            };
            if value.is_instance_of::<PyBool>() || !value.is_instance_of::<PyInt>() {
                return Err(PyValueError::new_err(format!("invalid {name}")));
            }
            value
                .extract()
                .map_err(|_| PyValueError::new_err(format!("invalid {name}")))
        };
        let send_slots = integer("rust_send_slots", max_active)?;
        let recv_slots = integer("rust_recv_slots", max_active.saturating_mul(2).max(1024))?;
        if send_slots == 0 || recv_slots < max_active {
            return Err(PyValueError::new_err(
                "rust_send_slots must be positive and rust_recv_slots must cover max_active",
            ));
        }
        let attempts = u32::try_from(integer("max_send_retries", 3)?)
            .ok()
            .and_then(|n| n.checked_add(1))
            .and_then(NonZeroU32::new)
            .ok_or_else(|| PyValueError::new_err("invalid max_send_retries"))?;
        let seconds = match extra.get_item("delivery_timeout_s")? {
            Some(v) if !v.is_instance_of::<PyBool>() => py
                .get_type::<PyFloat>()
                .call1((v,))
                .and_then(|x| x.extract::<f64>())
                .map_err(|_| PyValueError::new_err("invalid delivery_timeout_s"))?,
            Some(_) => return Err(PyValueError::new_err("invalid delivery_timeout_s")),
            None => 30.0,
        };
        let maximum = py
            .import("threading")?
            .getattr("TIMEOUT_MAX")?
            .extract::<f64>()?;
        if !(seconds > 0.0 && seconds <= maximum) {
            return Err(PyValueError::new_err("invalid delivery_timeout_s"));
        }
        if !input_wait_s.is_finite() {
            return Err(PyValueError::new_err("invalid input_wait_timeout_s"));
        }
        let input_wait = if streaming || input_wait_s <= 0.0 {
            None
        } else {
            Some(
                Duration::try_from_secs_f64(input_wait_s)
                    .map_err(|_| PyValueError::new_err("invalid input_wait_timeout_s"))?,
            )
        };
        Ok(Self {
            stage,
            scope,
            atomic,
            streaming,
            send_slots,
            recv_slots,
            attempts,
            delivery: Duration::from_secs_f64(seconds),
            input_wait,
        })
    }
}
