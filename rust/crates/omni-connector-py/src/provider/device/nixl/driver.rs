// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Single-writer SDK state. Waiting for DONE never blocks an unrelated
//! registration. Only exact terminal handles may release remote ownership.

use super::agent::{Agent, Owner};
use super::claims::{Claim, Reaper};
use super::host::{Command, Lane, ReadAnswer, Receive};
use super::regions::Outgoing;
use crate::codec;
use omni_connector_runtime::control::Listener;
use omni_connector_runtime::transport::Error;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::collections::HashMap;
use std::sync::{atomic::Ordering, Arc};
use std::time::{Duration, Instant};

const TICK: Duration = Duration::from_millis(10);

fn invalid() -> PyErr {
    PyRuntimeError::new_err("NIXL operation expired, abandoned or closed")
}

struct Active {
    owner: Owner,
    claim: Claim,
    end: Instant,
    answer: Option<ReadAnswer>,
}

impl Active {
    fn reject(&mut self, lane: &Lane, error: PyErr) {
        if let Some(tx) = self.answer.take() {
            self.owner.retain();
            self.claim.fault();
            lane.failed_reads.fetch_add(1, Ordering::Release);
            let _ = tx.try_send(Err(error));
        }
    }
}

pub(super) struct Driver {
    lane: Arc<Lane>,
    agent: Agent,
    listener: Option<Listener>,
    sources: HashMap<String, Owner>,
    reads: Vec<Active>,
    readers: Vec<Option<Agent>>,
}

impl Driver {
    pub fn new(lane: Arc<Lane>, agent: Agent, listener: Option<Listener>) -> Self {
        Self {
            readers: (0..lane.cfg.read_agents).map(|_| None).collect(),
            lane,
            agent,
            listener,
            sources: HashMap::new(),
            reads: Vec::new(),
        }
    }

    fn retire(&mut self, py: Python<'_>, owner: Owner) {
        if owner.release(py).is_err() {
            self.lane.quarantined.fetch_add(1, Ordering::Relaxed);
            self.lane.sender_fault.store(true, Ordering::Release);
        }
    }

    fn publish(
        &mut self,
        py: Python<'_>,
        output: Outgoing,
        end: Instant,
        dispatch: Option<&super::Dispatch>,
    ) -> PyResult<Py<PyDict>> {
        if self.lane.sender_fault.load(Ordering::Acquire) {
            return Err(PyRuntimeError::new_err("NIXL source agent quarantined"));
        }
        if self.lane.closing() || end <= Instant::now() {
            return Err(invalid());
        }
        let Outgoing {
            charge,
            buffers,
            metadata,
            groups,
        } = output;
        let generation = charge.generation().to_owned();
        let mut owner = Owner::new(py, &self.agent, buffers, Some(charge));
        let result: PyResult<()> = (|| {
            for group in groups {
                owner.register(py, &self.agent, &group)?;
            }
            metadata
                .bind(py)
                .set_item("agent_metadata", self.agent.metadata(py)?)?;
            let wire = codec::encode(py, metadata.bind(py).as_any())?;
            if end <= Instant::now() {
                return Err(invalid());
            }
            let book = &self.lane.book;
            py.detach(|| {
                book.publish_if(owner.charge(), wire, self.lane.cfg.lease, || {
                    Instant::now() < end && dispatch.is_none_or(|d| d.permit.publishable())
                })?;
                if let Some(order) = dispatch {
                    (order.committed)();
                }
                Ok::<_, std::io::Error>(())
            })?;
            Ok(())
        })();
        if let Err(error) = result {
            self.retire(py, owner);
            return Err(error);
        }
        self.sources.insert(generation, owner);
        Ok(metadata)
    }

    fn receive(&mut self, py: Python<'_>, work: Receive) {
        if self.lane.closing() || work.end <= Instant::now() || work.claim.cancelled() {
            let _ = work.answer.try_send(Err(invalid()));
            return;
        }
        let Receive {
            input,
            mut claim,
            end,
            answer,
        } = work;
        // Independent wrappers prevent changing peer descriptors or failed
        // removal from invalidating another READ. A duplex endpoint retains
        // its primary wrapper exclusively for the publishing side.
        let slot = claim.slot();
        let agent = if self.listener.is_none() && slot == 0 {
            &self.agent
        } else {
            if self.readers[slot].is_none() {
                match Agent::open(py, &self.lane.cfg, false) {
                    Ok(a) => {
                        self.readers[slot] = Some(a);
                        self.lane.read_agents.fetch_add(1, Ordering::Relaxed);
                    }
                    Err(error) => {
                        let _ = answer.try_send(Err(error));
                        return;
                    }
                }
            }
            self.readers[slot].as_ref().expect("read agent installed")
        };
        claim.dispatched();
        let mut read = Active {
            owner: Owner::new(py, agent, input.buffers, None),
            claim,
            end,
            answer: Some(answer),
        };
        if let Err(error) = read.owner.start(py, agent, input.agent, input.reads, || {
            if self.lane.closing() || read.claim.cancelled() || Instant::now() >= end {
                Err(invalid())
            } else {
                Ok(())
            }
        }) {
            read.reject(&self.lane, error);
        }
        self.reads.push(read);
    }

    fn poll(&mut self, py: Python<'_>) {
        let mut active = std::mem::take(&mut self.reads);
        for mut read in active.drain(..) {
            if read.answer.is_some() && (read.end <= Instant::now() || read.claim.cancelled()) {
                read.reject(&self.lane, invalid());
            }
            let done = match read.owner.poll(py) {
                Ok(done) => done,
                Err(error) => {
                    read.reject(&self.lane, error);
                    false
                }
            };
            if !done {
                self.reads.push(read);
                continue;
            }
            if read.answer.is_none() {
                self.lane.failed_reads.fetch_sub(1, Ordering::Release);
            }
            // poll() was true, so every submitted handle reported DONE
            // or no DMA was ever submitted. A failing local release must
            // quarantine its wrapper without pinning the remote source.
            let released = read.owner.release(py);
            read.claim.terminal(released.is_err());
            match released {
                Ok(buffers) => {
                    if let Some(tx) = read.answer {
                        let _ = tx.try_send(Ok((buffers, read.claim)));
                    }
                }
                Err(error) => {
                    self.lane.quarantined.fetch_add(1, Ordering::Relaxed);
                    if let Some(tx) = read.answer {
                        let _ = tx.try_send(Err(error));
                    }
                }
            }
        }
        self.lane
            .deferred
            .store(self.reads.len(), Ordering::Release);
    }

    pub fn run(
        &mut self,
        py: Python<'_>,
        main: &Bound<'_, PyAny>,
        reaper: &Reaper,
    ) -> PyResult<()> {
        loop {
            if !main.call_method0("is_alive")?.is_truthy()? {
                // CPython will join this host before ordinary atexit handlers.
                // Drop retains resources for which no terminal state exists.
                self.lane.stop();
                break;
            }
            if !reaper.running() || self.listener.as_ref().is_some_and(|l| !l.is_running()) {
                return Err(PyRuntimeError::new_err(
                    "NIXL control listener stopped unexpectedly",
                ));
            }
            let wait = if self.reads.is_empty() {
                TICK
            } else {
                TICK.min(self.lane.cfg.poll)
            };
            let command = py.detach(|| self.lane.next(wait));
            if let Some(command) = command {
                match command {
                    Command::Publish(output, end, tx) => {
                        let _ = tx.try_send(self.publish(py, output, end, None));
                    }
                    Command::Ordered(job) => {
                        let super::ordered::Job {
                            output,
                            end,
                            dispatch,
                            answer,
                        } = *job;
                        let result = (dispatch.begin)().and_then(|()| {
                            self.publish(py, output, end, Some(&dispatch))
                                .map(|_| ())
                                .map_err(|e| Error::Permanent(std::io::Error::other(e.to_string())))
                        });
                        let _ = answer.try_send(result);
                    }
                    Command::Read(input) => self.receive(py, input),
                }
            }
            self.poll(py);
            self.lane.book.expire(Instant::now());
            for generation in self.lane.book.take_retired() {
                if let Some(owner) = self.sources.remove(&generation) {
                    self.retire(py, owner);
                }
            }
            if self.lane.closing()
                && self.sources.is_empty()
                && self.reads.is_empty()
                && self.lane.claims.settled()
            {
                break;
            }
        }
        if let Some(mut listener) = self.listener.take() {
            py.detach(move || listener.close())?;
        }
        Ok(())
    }
}
