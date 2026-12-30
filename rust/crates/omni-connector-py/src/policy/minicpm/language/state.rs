// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! A handoff is prepared against one immutable cursor. The asynchronous
//! orchestrator commits only after submit_initial/submit_update succeeds.
//! Synchronous callers accept when the transform returns successfully.

use super::*;
use std::sync::OnceLock;

const KEY: &str = "minicpmo45_tts_handoff";
const IN_FLIGHT: &str = "minicpmo45_tts_submission";
const TAGS: [&str; 5] = ["session_id", "epoch", "turn_id", "model_turn_id", "fence"];

// The marker contains no staged speech or history. If the submit future is
// cancelled or returns an ambiguous error, only this fence stays on the owner.
#[pyclass(frozen, module = "_omni_shm")]
struct Admission;

fn idle(states: &Bound<'_, PyAny>) -> PyResult<()> {
    if states.is_instance_of::<PyDict>() && states.contains(IN_FLIGHT)? {
        return Err(PyRuntimeError::new_err(
            "unresolved MiniCPM-o submission on this worker request",
        ));
    }
    Ok(())
}

fn stale() -> PyErr {
    PyRuntimeError::new_err("stale MiniCPM-o handoff after a request, epoch or turn change")
}

#[derive(Default, Clone, Copy)]
pub(super) struct Delegation {
    pub muted: bool,
    pub flushed: bool,
    pub active: bool,
}

#[pyclass(frozen, module = "_omni_shm")]
pub(super) struct Cursor {
    #[pyo3(get)]
    pub request_id: String,
    pub generation: Option<i64>,
    session: Option<String>,
    epoch: Option<i64>,
    pub sent: std::sync::Arc<Vec<i64>>,
    #[pyo3(get)]
    pub turn_id: Option<i64>,
    #[pyo3(get)]
    pub condition_seq: i64,
    pub tail: String,
    pub delegate: Delegation,
    pub decoder: Option<Py<PyAny>>,
}

impl Cursor {
    fn fork(&self, py: Python<'_>) -> Self {
        Self {
            request_id: self.request_id.clone(),
            generation: self.generation,
            session: self.session.clone(),
            epoch: self.epoch,
            sent: self.sent.clone(),
            turn_id: self.turn_id,
            condition_seq: self.condition_seq,
            tail: self.tail.clone(),
            delegate: self.delegate,
            // DecodeStream is copied lazily before the successor steps it.
            decoder: self.decoder.as_ref().map(|d| d.clone_ref(py)),
        }
    }

    pub fn reset_turn(&mut self) {
        self.tail.clear();
        self.delegate = Delegation::default();
        self.decoder = None;
    }
}

struct Source {
    row: Py<PyAny>,
    id: String,
    generation: Option<i64>,
}
struct Stamp {
    context: Py<PyAny>,
    states: Py<PyAny>,
    duplex: Py<PyAny>,
    tags: Vec<Py<PyAny>>,
    previous: Py<PyAny>,
    sources: Py<PyList>,
    rows: Vec<Source>,
}

fn generation(row: &Bound<'_, PyAny>) -> PyResult<Option<i64>> {
    attr(row, "segment_generation")?.extract()
}

impl Stamp {
    fn capture(input: Call<'_, '_>) -> PyResult<Self> {
        let py = input.sources.py();
        let context = input
            .context
            .cloned()
            .unwrap_or_else(|| py.None().into_bound(py));
        let bound = match context.cast::<Receipt>() {
            Ok(receipt) => receipt.get().context.bind(py),
            Err(_) => &context,
        };
        let states = attr(bound, "bridge_states")?;
        idle(&states)?;
        let duplex = get(&states, "duplex")?;
        let tags = TAGS
            .iter()
            .map(|key| get(&duplex, key).map(Bound::unbind))
            .collect::<PyResult<_>>()?;
        let previous = get(&states, KEY)?;
        let sources = input.sources.cast::<PyList>()?.clone();
        let rows = sources
            .iter()
            .map(|row| {
                let id = row.getattr("request_id")?.str()?.to_str()?.to_owned();
                Ok(Source {
                    generation: generation(&row)?,
                    row: row.unbind(),
                    id,
                })
            })
            .collect::<PyResult<_>>()?;
        Ok(Self {
            context: bound.clone().unbind(),
            states: states.unbind(),
            duplex: duplex.unbind(),
            tags,
            previous: previous.unbind(),
            sources: sources.unbind(),
            rows,
        })
    }

    fn status(&self, py: Python<'_>) -> PyResult<Status> {
        let list = self.sources.bind(py);
        if list.len() != self.rows.len() {
            return Ok(Status::Replaced);
        }
        for (index, prior) in self.rows.iter().enumerate() {
            let row = list.get_item(index)?;
            if !row.is(prior.row.bind(py))
                || row.getattr("request_id")?.str()?.to_str()? != prior.id
            {
                return Ok(Status::Replaced);
            }
            if generation(&row)? != prior.generation {
                return Ok(Status::Replaced);
            }
        }
        let states = attr(self.context.bind(py), "bridge_states")?;
        if !states.is(self.states.bind(py)) || !get(&states, KEY)?.is(self.previous.bind(py)) {
            return Ok(Status::Replaced);
        }
        let duplex = get(&states, "duplex")?;
        if !duplex.is(self.duplex.bind(py)) {
            return Ok(Status::Replaced);
        }
        let mut changed = false;
        for (index, key) in TAGS.iter().enumerate() {
            if !get(&duplex, key)?.eq(self.tags[index].bind(py))? {
                if *key == "session_id" {
                    return Ok(Status::Replaced);
                }
                changed = true;
            }
        }
        Ok(if changed {
            Status::Advanced
        } else {
            Status::Current
        })
    }
}

#[derive(PartialEq)]
enum Status {
    Current,
    Advanced,
    Replaced,
}

pub(super) struct Transaction<'py> {
    py: Python<'py>,
    stamp: Stamp,
    config: Bound<'py, PyAny>,
    pub cursor: Option<Cursor>,
    pub model_turn: Option<i64>,
    bump: bool,
}

impl<'py> Transaction<'py> {
    pub fn new(input: Call<'_, 'py>) -> PyResult<Self> {
        let py = input.sources.py();
        let stamp = Stamp::capture(input)?;
        let duplex = stamp.duplex.bind(py);
        let turn = if duplex.is_instance_of::<PyDict>() && duplex.contains("model_turn_id")? {
            stamp.tags[3].bind(py)
        } else {
            stamp.tags[2].bind(py)
        };
        let model_turn = if turn.is_instance_of::<PyInt>() {
            Some(turn.extract()?)
        } else {
            None
        };
        // Syncing a duplex append replaces both config dictionaries, even
        // in the middle of the same turn. Project a stable row without
        // treating a configuration refresh as an ownership transition.
        let config = if let Ok(owner) = duplex.cast::<PyDict>() {
            let row = owner.copy()?;
            for key in ["runtime_config", "session_config"] {
                if let Ok(config) = get(owner, key)?.cast::<PyDict>() {
                    row.set_item(key, config.copy()?)?;
                }
            }
            row.into_any()
        } else {
            duplex.clone()
        };
        Ok(Self {
            py,
            stamp,
            config,
            cursor: None,
            model_turn,
            bump: false,
        })
    }

    pub fn check(&self) -> PyResult<()> {
        idle(self.stamp.states.bind(self.py))?;
        if self.stamp.status(self.py)? != Status::Current {
            return Err(stale());
        }
        Ok(())
    }

    pub fn context(&self) -> &Bound<'py, PyAny> {
        self.stamp.context.bind(self.py)
    }

    pub fn request(&self, index: usize) -> (&Bound<'py, PyAny>, &str) {
        let source = &self.stamp.rows[index];
        (source.row.bind(self.py), &source.id)
    }

    pub fn start(&mut self, index: usize) -> PyResult<bool> {
        if !self.stamp.states.bind(self.py).is_instance_of::<PyDict>() {
            return Ok(false);
        }
        let source = &self.stamp.rows[index];
        let session = self.stamp.tags[0]
            .bind(self.py)
            .extract::<Option<String>>()?;
        let epoch = self.stamp.tags[1].bind(self.py).extract::<Option<i64>>()?;
        let prior = self.stamp.previous.bind(self.py);
        if self.cursor.is_none() && !prior.is_none() {
            if let Ok(owner) = prior.cast::<Cursor>() {
                self.cursor = Some(owner.get().fork(self.py));
            } else if !prior.cast::<PyDict>().is_ok_and(|d| {
                d.len() <= 1 && (d.is_empty() || d.contains("request_id").unwrap_or(false))
            }) {
                return Err(PyValueError::new_err(
                    "invalid native Talker streaming state",
                ));
            }
        }
        if let Some(old) = self.cursor.as_mut() {
            if old.request_id == source.id && old.session == session {
                if epoch < old.epoch
                    || old
                        .generation
                        .zip(source.generation)
                        .is_some_and(|(old, next)| next < old)
                {
                    return Err(stale());
                }
                if old.epoch != epoch {
                    // Interrupting a turn keeps the worker request alive.
                    // Prefix comparison detects an actual token restart;
                    // the scheduler's condition sequence never restarts.
                    old.reset_turn();
                    old.epoch = epoch;
                }
                old.generation = source.generation.or(old.generation);
                return Ok(true);
            }
        }
        self.cursor = Some(Cursor {
            request_id: source.id.clone(),
            session,
            epoch,
            generation: source.generation,
            sent: Default::default(),
            turn_id: None,
            condition_seq: -1,
            tail: String::new(),
            delegate: Delegation::default(),
            decoder: None,
        });
        Ok(true)
    }

    pub fn duplex(&self) -> &Bound<'py, PyAny> {
        &self.config
    }

    pub fn next_turn(&mut self) -> PyResult<()> {
        if self.duplex().is_instance_of::<PyDict>() {
            let current = self.model_turn.or((!self.duplex().contains("turn_id")?
                && !self.duplex().contains("model_turn_id")?)
            .then_some(0));
            if let Some(turn) = current {
                self.model_turn = Some(turn.checked_add(1).ok_or_else(stale)?);
                self.bump = true;
            }
        }
        Ok(())
    }

    pub fn finish(self, input: Call<'_, 'py>) -> PyResult<()> {
        self.check()?;
        let Some(cursor) = self.cursor else {
            return Ok(());
        };
        let commit = Commit {
            stamp: self.stamp,
            next: Py::new(self.py, cursor)?,
            turn: self.model_turn.filter(|_| self.bump),
            admission: OnceLock::new(),
        };
        if let Some(receipt) = input.context.and_then(|c| c.cast::<Receipt>().ok()) {
            receipt.get().pending.set(commit).map_err(|_| stale())
        } else {
            commit.install(self.py, false)
        }
    }
}

struct Commit {
    stamp: Stamp,
    next: Py<Cursor>,
    turn: Option<i64>,
    admission: OnceLock<Py<Admission>>,
}

impl Commit {
    fn interrupted(&self, py: Python<'_>, delivered: bool) -> PyResult<()> {
        // Preserve a monotonic position within cumulative input. A turn
        // abandoned before submission must not consume a transport sequence,
        // but it must not hide the next unit behind its abandoned prefix.
        let mut cursor = self.next.get().fork(py);
        cursor.reset_turn();
        cursor.turn_id = None;
        if !delivered {
            cursor.condition_seq = self
                .stamp
                .previous
                .bind(py)
                .cast::<Cursor>()
                .ok()
                .map(|prior| prior.get())
                .filter(|prior| {
                    prior.session == cursor.session && prior.request_id == cursor.request_id
                })
                .map_or(-1, |prior| prior.condition_seq);
        }
        self.stamp
            .states
            .bind(py)
            .cast::<PyDict>()?
            .set_item(KEY, Py::new(py, cursor)?)
    }

    fn begin(&self, py: Python<'_>) -> PyResult<bool> {
        let states = self.stamp.states.bind(py).cast::<PyDict>()?;
        idle(states)?;
        match self.stamp.status(py)? {
            Status::Current => {
                let marker = Py::new(py, Admission)?;
                self.admission
                    .set(marker.clone_ref(py))
                    .map_err(|_| stale())?;
                states.set_item(IN_FLIGHT, marker)?;
                Ok(true)
            }
            Status::Advanced => {
                self.interrupted(py, false)?;
                Ok(false)
            }
            Status::Replaced => Ok(false),
        }
    }

    fn install(&self, py: Python<'_>, accepted: bool) -> PyResult<()> {
        let status = self.stamp.status(py)?;
        let states = self.stamp.states.bind(py).cast::<PyDict>()?;
        match status {
            Status::Current => {
                // The prior values stay pinned by the stamp during these
                // writes; their destructors cannot observe a partial update.
                states.set_item(KEY, self.next.bind(py))?;
                if let Some(turn) = self.turn {
                    self.stamp
                        .duplex
                        .bind(py)
                        .cast::<PyDict>()?
                        .set_item("model_turn_id", turn)?;
                }
            }
            Status::Advanced if accepted => self.interrupted(py, true)?,
            Status::Replaced if accepted => {}
            _ => return Err(stale()),
        }
        Ok(())
    }
}

#[pyclass(frozen, module = "_omni_shm")]
pub(in crate::policy) struct Receipt {
    context: Py<PyAny>,
    pending: OnceLock<Commit>,
}
impl Receipt {
    pub(in crate::policy) fn new(context: Py<PyAny>) -> Self {
        Self {
            context,
            pending: OnceLock::new(),
        }
    }
}

#[pymethods]
impl Receipt {
    fn __getattr__<'py>(&self, py: Python<'py>, key: &str) -> PyResult<Bound<'py, PyAny>> {
        self.context.bind(py).getattr(key)
    }

    fn begin_submit(&self, py: Python<'_>) -> PyResult<bool> {
        match self.pending.get() {
            Some(change) => change.begin(py),
            None => Ok(true),
        }
    }

    fn accepted(&self, py: Python<'_>) -> PyResult<()> {
        if let Some(change) = self.pending.get() {
            let states = change.stamp.states.bind(py).cast::<PyDict>()?;
            let Some(marker) = change.admission.get() else {
                return Err(stale());
            };
            if get(states, IN_FLIGHT)?.is(marker.bind(py)) {
                change.install(py, true)?;
                states.del_item(IN_FLIGHT)?;
            }
        }
        Ok(())
    }
}
