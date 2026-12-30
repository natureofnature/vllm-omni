// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! One-shot deadline calls must be visible to CPython's shutdown join.
//! There is no idle pool or Python atexit hook. The Rust job retains its
//! SDK and key even when its caller gives up waiting.

use super::Store;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

const CAPACITY: usize = 32;
type Thread = Arc<Py<PyAny>>;

#[derive(Default)]
struct State {
    starting: usize,
    threads: Vec<Thread>,
    retired: bool,
    retirement: Option<Arc<Store>>,
    retiring: bool,
}

pub(in crate::provider) struct Workers {
    state: Mutex<State>,
    changed: Condvar,
    main_thread: Py<PyAny>,
}

impl Workers {
    pub(in crate::provider) fn new(py: Python<'_>) -> PyResult<Arc<Self>> {
        Ok(Arc::new(Self {
            state: Mutex::default(),
            changed: Condvar::new(),
            main_thread: py
                .import("threading")?
                .call_method0("main_thread")?
                .unbind(),
        }))
    }

    pub(in crate::provider) fn defer_retirement(&self, store: Arc<Store>) {
        // Keep the last SDK lease here until an interpreter-registered
        // worker actually owns it. Failed starts leave the client fenced
        // for a later explicit close/drain retry, never a caller-side drop.
        self.state.lock().unwrap().retirement = Some(store);
        self.changed.notify_all();
    }

    pub(in crate::provider) fn start_retirement(self: &Arc<Self>, py: Python<'_>) -> PyResult<()> {
        {
            let mut state = self.state.lock().unwrap();
            if state.retirement.is_none() || state.retiring {
                return Ok(());
            }
            state.starting += 1;
            state.retiring = true;
        }
        let permit = Permit(self);
        let result = (|| {
            // Python runs ordinary atexit handlers after its non-daemon
            // joins. At that point starting another thread is unsafe or
            // forbidden, and sys.is_finalizing() can still be false.
            if !self
                .main_thread
                .bind(py)
                .call_method0("is_alive")?
                .is_truthy()?
            {
                self.release_retirement();
                return Ok(());
            }
            permit.launch(py, Action::Retire(Arc::clone(self)), "omni-store-close")
        })();
        if result.is_err() {
            self.state.lock().unwrap().retiring = false;
        }
        result
    }

    fn release_retirement(&self) {
        let client = self.state.lock().unwrap().retirement.take();
        drop(client);
    }

    pub(super) fn reserve(&self, py: Python<'_>) -> PyResult<Option<Permit<'_>>> {
        self.join(py, Instant::now(), Duration::ZERO)?;
        let mut state = self.state.lock().unwrap();
        if state.starting + state.threads.len() >= CAPACITY {
            return Ok(None);
        }
        state.starting += 1;
        Ok(Some(Permit(self)))
    }

    pub(super) fn retired(&self) {
        self.state.lock().unwrap().retired = true;
        self.changed.notify_all();
    }

    // Only clone handles under the lock. Both join and the last Python
    // decref must run after releasing it. Never join the calling thread.
    fn join(&self, py: Python<'_>, start: Instant, budget: Duration) -> PyResult<()> {
        let threads = self.state.lock().unwrap().threads.clone();
        if threads.is_empty() {
            return Ok(());
        }
        let current = py.import("threading")?.call_method0("current_thread")?;
        for handle in &threads {
            let thread = handle.bind(py);
            if current.is(thread) {
                continue;
            }
            let wait = budget
                .saturating_sub(start.elapsed())
                .min(Duration::from_secs(1));
            if wait.is_zero() && thread.call_method0("is_alive")?.is_truthy()? {
                continue;
            }
            thread.call_method1("join", (wait.as_secs_f64(),))?;
            if !thread.call_method0("is_alive")?.is_truthy()? {
                self.state
                    .lock()
                    .unwrap()
                    .threads
                    .retain(|t| !Arc::ptr_eq(t, handle));
            }
        }
        Ok(())
    }

    pub(in crate::provider) fn drain(&self, py: Python<'_>, budget: Duration) -> PyResult<bool> {
        let start = Instant::now();
        loop {
            self.join(py, start, budget)?;
            let drained = {
                let state = self.state.lock().unwrap();
                state.retired && state.starting == 0 && state.threads.is_empty()
            };
            if drained || start.elapsed() >= budget {
                return Ok(drained);
            }
            py.detach(|| {
                let state = self.state.lock().unwrap();
                let remaining = budget.saturating_sub(start.elapsed());
                if !state.retired || state.starting > 0 {
                    drop(
                        self.changed
                            .wait_timeout(state, remaining.min(Duration::from_millis(10)))
                            .unwrap(),
                    );
                }
            });
        }
    }
}

pub(super) struct Permit<'a>(&'a Workers);

impl Permit<'_> {
    pub(super) fn write(self, py: Python<'_>, job: super::cache::Write) -> PyResult<()> {
        self.launch(py, Action::Write(job), "omni-store-cache-put")
    }

    pub(super) fn start(self, py: Python<'_>, job: Job) -> PyResult<()> {
        self.launch(py, Action::Read(job), "omni-store-get")
    }

    fn launch(self, py: Python<'_>, action: Action, name: &str) -> PyResult<()> {
        let target = Py::new(py, Task(Mutex::new(Some(action))))?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("target", &target)?;
        kwargs.set_item("name", name)?;
        kwargs.set_item("daemon", false)?;
        let thread = match py
            .import("threading")
            .and_then(|m| m.getattr("Thread"))
            .and_then(|cls| cls.call((), Some(&kwargs)))
        {
            Ok(thread) => thread,
            Err(error) => {
                let unstarted = target.get().0.lock().unwrap().take();
                drop(unstarted);
                return Err(error);
            }
        };
        let started = thread.call_method0("start");
        if started.is_err() {
            // A failure before admission must relinquish the slot even
            // if a traceback retains the Python Thread or its target.
            let unstarted = target.get().0.lock().unwrap().take();
            if unstarted.is_some() {
                return started.map(|_| ());
            }
        }
        self.0
            .state
            .lock()
            .unwrap()
            .threads
            .push(Arc::new(thread.unbind()));
        started.map(|_| ())
    }
}

impl Drop for Permit<'_> {
    fn drop(&mut self) {
        self.0.state.lock().unwrap().starting -= 1;
        self.0.changed.notify_all();
    }
}

pub(super) struct Job {
    pub store: Arc<Store>,
    pub key: String,
    pub end: Duration,
}

impl Drop for Job {
    fn drop(&mut self) {
        // Covers Thread construction/start failure and unwinding. A normal
        // completion consumes the key before delivering to the waiter.
        if !self.key.is_empty() {
            self.store.retire(&self.key);
        }
    }
}

enum Action {
    Read(Job),
    Write(super::cache::Write),
    Retire(Arc<Workers>),
}

#[pyclass(frozen)]
struct Task(Mutex<Option<Action>>);

#[pymethods]
impl Task {
    fn __call__(&self, py: Python<'_>) {
        let action = self.0.lock().unwrap().take();
        match action {
            Some(Action::Write(job)) => job.run(py),
            Some(Action::Read(mut job)) => {
                let result = job.store.fetch(py, &job.key, Some(job.end));
                let sender = job.store.retire(&job.key);
                job.key.clear();
                if let Some(sender) = sender {
                    let _ = sender.send(result);
                }
            }
            Some(Action::Retire(workers)) => workers.release_retirement(),
            None => {}
        }
    }
}
