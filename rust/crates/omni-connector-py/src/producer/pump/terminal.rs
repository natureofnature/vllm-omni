// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! A single pump for ordinary Thinker frames and frame-locked EOF. The
//! timeline has no cohort decision: after a host copy resolves, its rows
//! can progress independently while retaining FIFO order within each epoch.
use super::*;
use crate::endpoint::{Progress, Window};
use std::rc::Rc;

enum Job {
    Lifecycle(Box<Command>),
    Frame {
        // The shared charge survives building, admission and final ACK.
        batch: Rc<()>,
        step: Option<Step>,
        deadline: Duration,
    },
    Terminal {
        remaining: usize,
        deadline: Duration,
    },
}

impl Job {
    fn deadline(&self) -> Duration {
        match self {
            Self::Frame { deadline, .. } | Self::Terminal { deadline, .. } => *deadline,
            Self::Lifecycle(_) => unreachable!("lifecycle has no delivery"),
        }
    }
}

struct Lane {
    epoch: Epoch,
    jobs: VecDeque<Job>,
}

#[derive(Default)]
struct Timeline {
    lanes: HashMap<u64, Lane>,
    ready: VecDeque<u64>,
    released: usize,
}

impl Timeline {
    fn push(&mut self, epoch: Epoch, job: Job) {
        self.lanes
            .entry(epoch.id)
            .or_insert_with(|| {
                self.ready.push_back(epoch.id);
                Lane {
                    epoch,
                    jobs: VecDeque::new(),
                }
            })
            .jobs
            .push_back(job);
    }

    fn accept(&mut self, owner: &Producer, work: Work<Batch, Command>) -> PyResult<()> {
        match work {
            Work::Batch(epochs, batch) => {
                if epochs.len() != batch.frames.len() {
                    return Err(PyRuntimeError::new_err(
                        "inconsistent producer batch length",
                    ));
                }
                let deadline = owner.endpoint.get().deadline()?;
                let charge = Rc::new(());
                for (epoch, frame) in epochs.into_iter().zip(batch.frames) {
                    if let Some(epoch) = epoch {
                        self.push(
                            epoch,
                            Job::Frame {
                                batch: charge.clone(),
                                step: Some(Step {
                                    frame,
                                    finished: false,
                                    segment: None,
                                    allow_defer: !batch.tagged,
                                }),
                                deadline,
                            },
                        );
                    }
                }
                if Rc::strong_count(&charge) == 1 {
                    self.released += 1;
                }
            }
            Work::Control(Command::Terminal(terms, Some(deadline))) => {
                for entry in terms {
                    // The native timeline is a stage-zero sender. Its endpoint
                    // cannot register an inbound prewarm.
                    if entry.prewarmed.is_some() {
                        return Err(PyRuntimeError::new_err(
                            "unexpected prewarmed source terminal",
                        ));
                    }
                    self.push(
                        entry.epoch,
                        Job::Terminal {
                            remaining: 0,
                            deadline,
                        },
                    );
                }
            }

            Work::Control(command) => {
                let epoch = match &command {
                    Command::Register(e, _)
                    | Command::Replay(e)
                    | Command::Reset(e, ..)
                    | Command::Commit(e, _) => e.clone(),
                    Command::Terminal(..) => {
                        return Err(PyRuntimeError::new_err("missing duplex terminal budget"))
                    }
                };
                self.push(epoch, Job::Lifecycle(Box::new(command)));
            }
            Work::Retire(_) => unreachable!("retirement is coordinated with the window"),
        }
        Ok(())
    }

    // A frame is popped only after its decision, or after withdrawal
    // without admission. The last frame returns its cohort's one credit.
    fn release(&mut self, job: Job) {
        if let Job::Frame { batch, .. } = job {
            self.released += usize::from(Rc::strong_count(&batch) == 1);
        }
    }

    fn remove(&mut self, id: u64) {
        if let Some(lane) = self.lanes.remove(&id) {
            self.ready.retain(|slot| *slot != id);
            for job in lane.jobs {
                self.release(job);
            }
        }
    }

    fn monitor(
        &mut self,
        py: Python<'_>,
        owner: &Producer,
        worker: &Worker,
        progress: bool,
    ) -> PyResult<()> {
        if progress || self.released != 0 {
            let count = std::mem::take(&mut self.released);
            py.detach(|| {
                let mut shared = owner.lock();
                shared.held_batches -= count;
                shared.last_progress = Instant::now();
                shared.record_progress(worker);
                owner.changed.notify_all();
            });
            owner.endpoint.get().flush_releases(py)?;
        }
        Ok(())
    }

    /// Resolve controls between rows only. A newer epoch with the same
    /// request waits for its predecessor's last outstanding publication.
    fn prepare(
        &mut self,
        py: Python<'_>,
        owner: &Producer,
        worker: &mut Worker,
        retiring: &[Epoch],
    ) -> PyResult<Option<(u64, Duration)>> {
        let mut earliest = None;
        for _ in 0..self.ready.len() {
            let id = self.ready.pop_front().unwrap();
            let lane = self.lanes.get_mut(&id).unwrap();
            if retiring
                .iter()
                .any(|e| e.request == lane.epoch.request || e.stream == lane.epoch.stream)
            {
                self.ready.push_back(id);
                continue;
            }
            while matches!(lane.jobs.front(), Some(Job::Lifecycle(_))) {
                let Some(Job::Lifecycle(control)) = lane.jobs.pop_front() else {
                    unreachable!()
                };
                worker.process(py, owner, Work::Control(*control))?;
            }
            if let Some(head) = lane.jobs.front() {
                let deadline = head.deadline();
                if earliest.is_none_or(|(_, end)| deadline < end) {
                    earliest = Some((id, deadline));
                }
                self.ready.push_back(id);
            } else {
                self.lanes.remove(&id);
            }
        }
        Ok(earliest)
    }
}

impl Worker {
    pub(super) fn drive_timeline(
        &mut self,
        py: Python<'_>,
        owner: &Producer,
        first: Work<Batch, Command>,
    ) -> PyResult<()> {
        let mut timeline = Timeline::default();
        timeline.accept(owner, first)?;
        owner.endpoint.get().with_window(py, |window| {
            self.advance_timeline(py, owner, &mut timeline, window)
        })
    }

    fn advance_timeline(
        &mut self,
        py: Python<'_>,
        owner: &Producer,
        flow: &mut Timeline,
        window: &mut Window<'_>,
    ) -> PyResult<()> {
        loop {
            // Read the condition sequence first. An enqueue between this
            // scan and the transport wait cannot be lost.
            let revision = py.detach(|| window.revision());
            let Some((incoming, mut retiring)) = py.detach(|| {
                let mut shared = owner.lock();
                if owner.stopping.load(Ordering::Acquire) || shared.closed || shared.fault.is_some()
                {
                    return None;
                }
                let initial = shared.reserved();
                let mut work = Vec::new();
                while let Some(item) = shared.order.pop_queued() {
                    work.push(shared.handoff(item, owner.role));
                }
                // Only stale, unresolved reservations can lose their charge
                // here. A live batch transfers its charge to its rows.
                if shared.reserved() < initial {
                    owner.changed.notify_all();
                }
                Some((work, shared.order.retiring().cloned().collect::<Vec<_>>()))
            }) else {
                // with_window() settles any accepted IDs before release().
                return Ok(());
            };
            for work in incoming {
                flow.accept(owner, work)?;
            }
            let mut retired = false;
            let mut i = 0;
            while i < retiring.len() {
                let epoch = &retiring[i];
                if window.discard(epoch.id) {
                    flow.remove(epoch.id);
                    self.retire(py, owner, epoch)?;
                    retiring.swap_remove(i);
                    retired = true;
                } else {
                    i += 1;
                }
            }
            flow.monitor(py, owner, self, retired)?;
            let earliest = flow.prepare(py, owner, self, &retiring)?;
            let (id, decision) = match window.next(py, earliest, revision)? {
                Progress::Done => return Ok(()),
                Progress::Input => continue,
                Progress::Settled(id, decision) => (id, decision),
                step @ (Progress::Build | Progress::Expired(_)) => {
                    let i = flow
                        .ready
                        .iter()
                        .position(|&id| match step {
                            Progress::Expired(which) => which == id,
                            _ => !retiring.iter().any(|e| {
                                let next = &flow.lanes[&id].epoch;
                                e.request == next.request || e.stream == next.stream
                            }),
                        })
                        .expect("valid frame permit");
                    let id = flow.ready.remove(i).unwrap();
                    let lane = flow.lanes.get_mut(&id).unwrap();
                    match self.timeline_packet(py, owner, lane) {
                        Ok(Some(item)) => {
                            window.push(id, item);
                            continue;
                        }
                        Ok(None) => (id, Decision::Delivered),
                        Err(error)
                            if error.is_instance_of::<pyo3::exceptions::PyException>(py)
                                && !error.is_instance_of::<pyo3::exceptions::PyMemoryError>(py) =>
                        {
                            (id, Decision::Failed(error.to_string()))
                        }
                        Err(error) => return Err(error),
                    }
                }
            };
            let epoch = flow.lanes[&id].epoch.clone();
            let live = owner.is_live(py, &epoch);
            let mut refill = false;
            match decision {
                Decision::Failed(reason) if live => {
                    let client = self.states[&id].request.client;
                    self.fail_request(py, owner, &epoch, client, reason)?;
                }
                Decision::Skipped if live => {
                    if let Some(state) = self.states.get_mut(&id) {
                        state.failed = true;
                    }
                }
                Decision::Delivered if live => {
                    if let Some(Job::Terminal { remaining, .. }) =
                        flow.lanes.get_mut(&id).unwrap().jobs.front_mut()
                    {
                        if *remaining > 1 {
                            *remaining -= 1;
                            refill = true;
                        }
                    }
                }
                _ => {}
            }
            if refill {
                flow.ready.push_back(id);
            } else {
                let job = flow.lanes.get_mut(&id).unwrap().jobs.pop_front().unwrap();
                let retire = !live || matches!(job, Job::Terminal { .. });
                flow.release(job);
                if retire {
                    flow.remove(id);
                    self.retire(py, owner, &epoch)?;
                } else if flow.lanes[&id].jobs.is_empty() {
                    flow.lanes.remove(&id);
                } else {
                    flow.ready.push_back(id);
                }
            }
            flow.monitor(py, owner, self, true)?;
        }
    }

    fn timeline_packet(
        &mut self,
        py: Python<'_>,
        owner: &Producer,
        lane: &mut Lane,
    ) -> PyResult<Option<Delivery>> {
        let epoch = &lane.epoch;
        if !owner.is_live(py, epoch)
            || self
                .states
                .get(&epoch.id)
                .is_none_or(|s| s.failed || s.request.omit)
        {
            return Ok(None);
        }
        let job = lane.jobs.front_mut().unwrap();
        let deadline = job.deadline();
        if monotonic()? >= deadline {
            return Err(PyRuntimeError::new_err("admission expired"));
        }
        let step = match job {
            Job::Frame { step, .. } => step.take().expect("one frame build per admission"),
            Job::Terminal { remaining, .. } => {
                if *remaining == 0 {
                    *remaining = self
                        .policy
                        .as_ref()
                        .unwrap()
                        .terminal_backlog(&epoch.stream)
                        .max(1);
                }
                Step {
                    frame: Frame::default(),
                    finished: *remaining == 1,
                    segment: None,
                    allow_defer: false,
                }
            }
            Job::Lifecycle(_) => unreachable!("controls do not build packets"),
        };
        let terminal = matches!(job, Job::Terminal { .. });
        let Some(packet) = self.build(py, owner.role, epoch, step)? else {
            return if terminal {
                Err(PyRuntimeError::new_err("missing duplex terminal frame"))
            } else {
                Ok(None)
            };
        };
        // A Python model primitive may have invalidated the epoch. admit()
        // repeats this check under the registry lock after encoding.
        if !owner.is_live(py, epoch) {
            return Ok(None);
        }
        let data = codec::encode(py, packet.data.bind(py))?;
        self.encoded += 1;
        Ok(Some(Delivery {
            req: epoch.request.to_string(),
            epoch: epoch.id,
            key: format!("{}_{}_{}", epoch.stream, owner.role.stage, packet.index),
            data,
            deadline,
        }))
    }
}
