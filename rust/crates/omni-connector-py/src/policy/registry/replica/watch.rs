// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Bound a TP worker stuck in Gloo, holding the GIL, or tearing down Python.
//! Only the worker can trip its own MultiprocExecutor process sentinel.
//! There is no external signalling and no deadline while the worker is idle.

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle, ThreadId};
use std::time::{Duration, Instant};

fn invalid() -> PyErr {
    PyRuntimeError::new_err("not a live mixed MP worker command")
}

#[derive(Default)]
struct State {
    serial: u64,
    deadline: Option<Instant>,
    failed: bool,
    closed: bool,
}

struct Timer {
    pid: u32,
    state: Mutex<State>,
    changed: Condvar,
}

impl Timer {
    fn clean_stop(&self) -> bool {
        let mut state = self.state.lock().unwrap();
        while !state.closed {
            state = if let Some(deadline) = state.deadline {
                let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                    return false;
                };
                self.changed.wait_timeout(state, remaining).unwrap().0
            } else {
                self.changed.wait(state).unwrap()
            };
        }
        true
    }
}

#[pyclass(frozen, module = "_omni_shm")]
pub(crate) struct Watch {
    task: Option<JoinHandle<()>>,
    timer: Arc<Timer>,
    owner: ThreadId,
    budget: Duration,
}

impl Watch {
    pub(super) fn new(
        worker: &Bound<'_, PyAny>,
        enrollment: &str,
        rank: u32,
        parent: u32,
        child: u32,
        timeout: u32,
    ) -> PyResult<Self> {
        let py = worker.py();
        let mp = py.import("multiprocessing")?;
        let proc = mp.call_method0("current_process")?;
        let parent_proc = mp.call_method0("parent_process")?;
        let threading = py.import("threading")?;
        let entry = py
            .import("vllm.v1.executor.multiproc_executor")?
            .getattr("WorkerProc")?
            .getattr("worker_main")?;
        if rank >= 4
            || timeout < 8
            || child != std::process::id()
            || child == parent
            || parent_proc.is_none()
            || parent_proc.getattr("pid")?.extract::<u32>()? != parent
            || proc.getattr("pid")?.extract::<u32>()? != child
            || !proc.getattr("daemon")?.is_truthy()?
            || !proc.getattr("_target")?.is(&entry)
            || !proc.getattr("name")?.eq(format!("VllmWorker-{rank}"))?
            || !threading
                .call_method0("current_thread")?
                .is(&threading.call_method0("main_thread")?)
        {
            return Err(invalid());
        }
        // A process tree can also contain ordinary vLLM TP and UniProc
        // children. Match the actual registered mixed model in this worker.
        let wrapper = py
            .import("vllm.v1.worker.worker_base")?
            .getattr("WorkerWrapperBase")?;
        let plane_type = py
            .import("vllm_omni.worker.rust_full")?
            .getattr("RustFullDataPlane")?;
        if !worker.is_instance(&wrapper)? {
            return Err(invalid());
        }
        let runner = worker.getattr("worker")?.getattr("model_runner")?;
        let plane = runner.getattr("_omni_data_plane")?;
        let config = runner.getattr("vllm_config")?;
        let slot = config
            .getattr("model_config")?
            .getattr("stage_connector_config")?
            .get_item("_rust_full_replicas")?;
        if !plane.is_instance(&plane_type)?
            || !plane.getattr("_duplex_language")?.is_truthy()?
            || plane.getattr("_rank")?.extract::<u32>()? != rank
            || plane.getattr("_width")?.extract::<u32>()? != 4
            || slot.get_item("widths")?.extract::<Vec<u32>>()? != [1, 4, 1]
            || !slot.get_item("enrollment")?.eq(enrollment)?
            || config
                .getattr("scheduler_config")?
                .getattr("async_scheduling")?
                .extract::<bool>()?
            || timeout
                != py
                    .import("vllm.envs")?
                    .getattr("VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS")?
                    .extract::<u32>()?
        {
            return Err(invalid());
        }
        let timer = Arc::new(Timer {
            pid: child,
            state: Mutex::default(),
            changed: Condvar::new(),
        });
        // Prepare diagnostics up front. A separate nonblocking descriptor
        // does not change the worker's stderr flags or wait on a full pipe.
        use std::os::unix::fs::OpenOptionsExt;
        let stderr = std::fs::OpenOptions::new()
            .append(true)
            .custom_flags(libc::O_NONBLOCK | libc::O_NOCTTY | libc::O_CLOEXEC)
            .open("/proc/self/fd/2")
            .ok();
        let message = format!(
            "omni: TP rank {rank} worker {child} exceeded native command deadline, exiting 71\n"
        );
        let worker = timer.clone();
        let (tx, rx) = std::sync::mpsc::sync_channel(0);
        let task = thread::Builder::new()
            .name("omni-tp-guard".into())
            .spawn(move || {
                if tx.send(()).is_ok()
                    && !std::panic::catch_unwind(|| worker.clean_stop()).unwrap_or(false)
                    && std::process::id() == worker.pid
                {
                    // SAFETY: the owned fd and preformatted bytes remain
                    // live until _exit. No Python logging or atexit handlers.
                    unsafe {
                        if let Some(output) = &stderr {
                            use std::os::fd::AsRawFd;
                            libc::write(output.as_raw_fd(), message.as_ptr().cast(), message.len());
                        }
                        libc::_exit(71)
                    }
                }
            })?;
        rx.recv().map_err(|_| invalid())?;
        Ok(Self {
            task: Some(task),
            timer,
            owner: thread::current().id(),
            budget: Duration::from_millis(u64::from(timeout) * 750),
        })
    }

    fn state(&self) -> PyResult<std::sync::MutexGuard<'_, State>> {
        if self.timer.pid != std::process::id() || self.owner != thread::current().id() {
            return Err(invalid());
        }
        self.timer.state.lock().map_err(|_| invalid())
    }
}

#[pymethods]
impl Watch {
    fn arm(&self) -> PyResult<u64> {
        let mut state = self.state()?;
        if state.deadline.is_some() || state.closed {
            return Err(invalid());
        }
        state.serial = state.serial.checked_add(1).ok_or_else(invalid)?;
        state.deadline = Some(Instant::now() + self.budget);
        self.timer.changed.notify_one();
        Ok(state.serial)
    }
    fn success(&self, serial: u64) -> PyResult<()> {
        let mut state = self.state()?;
        if state.serial != serial
            || state.failed
            || state.deadline.is_none_or(|end| Instant::now() >= end)
        {
            return Err(invalid());
        }
        state.deadline = None;
        self.timer.changed.notify_one();
        Ok(())
    }
    fn fail(&self) -> PyResult<()> {
        let mut state = self.state()?;
        let stop = Instant::now() + Duration::from_secs(3);
        state.failed = true;
        state.deadline = Some(state.deadline.map_or(stop, |end| end.min(stop)));
        self.timer.changed.notify_one();
        Ok(())
    }
}

impl Drop for Watch {
    fn drop(&mut self) {
        if self.timer.pid != std::process::id() {
            return;
        }
        if let Ok(mut state) = self.timer.state.lock() {
            if state.deadline.is_some() {
                return;
            }
            state.closed = true;
            self.timer.changed.notify_one();
        }
        if let Some(task) = self.task.take() {
            let _ = task.join();
        }
    }
}
