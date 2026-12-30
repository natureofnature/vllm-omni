// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! One in-flight prefetch, with a Rust-owned result slot. Use an interpreter
//! registered thread so shutdown cannot race a detached CPython attachment.
use super::*;

pub(super) struct Pending {
    // All owners hold this allocation until they are done. A later
    // admission with the same wire ID gets a distinct generation.
    pub request: Arc<str>,
    pub lease: Arc<ReadLease>,
    result: Option<PyResult<Receipt>>,
    pub(super) consumed: bool,
    pub retired: bool,
    pub aborted: bool,
}

impl Pending {
    pub fn running(&self) -> bool {
        self.result.is_none()
    }

    pub fn owns(&self, owner: &Arc<str>) -> bool {
        Arc::ptr_eq(&self.request, owner)
    }
}

impl State {
    /// Discard a completed orphan only after its provider outcome is
    /// known. Dropping the receipt can call Python, so return it unlocked.
    fn retire_completed(&mut self) -> Option<Pending> {
        let pending = self.prefetch.take_if(|p| !p.running())?;
        if !self.closed && !pending.aborted && !matches!(pending.result, Some(Ok((None, 0)))) {
            self.poisoned.insert(pending.request.to_string());
        } else {
            self.receive_owners.remove(pending.request.as_ref());
        }
        Some(pending)
    }
}

struct Job {
    session: Arc<Session>,
    owner: Arc<str>,
    plan: Plan,
    address: Option<Address>,
    device: Option<Py<PyAny>>,
    end: Duration,
}

#[pyclass(frozen)]
struct Task(Mutex<Option<Job>>);

#[pymethods]
impl Task {
    fn __call__(&self, py: Python<'_>) {
        let Some(job) = self.0.lock().unwrap().take() else {
            return;
        };
        let result = job.run(py);
        let mut s = job.session.state.lock().unwrap();
        let Some(pending) = s.prefetch.as_mut().filter(|p| p.owns(&job.owner)) else {
            return;
        };
        pending.result = Some(result);
        let retired = pending.retired;
        let stale = if s.stopped || retired {
            s.retire_completed()
        } else {
            None
        };
        job.session.changed.notify_all();
        drop(s);
        drop(stale);
    }
}

fn accelerator(device: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(!device.getattr("type")?.eq("cpu")?)
}

fn platform(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    py.import("vllm_omni.platforms")?
        .getattr("current_omni_platform")
}

impl Job {
    fn run(&self, py: Python<'_>) -> PyResult<Receipt> {
        let device = self.device.as_ref().map(|d| d.bind(py));
        let load = || {
            Batch::receipt(self.session.fetch(
                py,
                &self.plan,
                device,
                self.address.clone(),
                self.end,
                Some(&self.owner),
            )?)
        };
        if let Some(device) = device {
            if accelerator(device)? {
                let accelerator = py.import("torch")?.getattr("accelerator")?;
                let index = device.getattr("index")?;
                if !index.is_none() {
                    accelerator.call_method1("set_device_index", (index,))?;
                }
                let platform = platform(py)?;
                let stream = platform.call_method0("Stream")?;
                let context = platform.call_method1("stream", (&stream,))?;
                context.call_method0("__enter__")?;
                let result = load();
                let fence = stream.call_method0("synchronize");
                context.call_method1("__exit__", (py.None(), py.None(), py.None()))?;
                fence?;
                return result;
            }
        }
        load()
    }
}

fn record_stream(py: Python<'_>, data: &Bound<'_, PyDict>) -> PyResult<()> {
    let packet = Packet::read(data)?;
    for tensor in packet.layers.iter().flatten().flatten() {
        let device = tensor.getattr("device")?;
        if accelerator(&device)? {
            let stream = py
                .import("torch")?
                .getattr("accelerator")?
                .call_method1("current_stream", (device,))?;
            tensor.call_method1("record_stream", (stream,))?;
        }
    }
    Ok(())
}

impl Session {
    pub(super) fn start(
        self: &Arc<Self>,
        py: Python<'_>,
        job: Option<&Bound<'_, PyDict>>,
        device: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let reader = self.groups.reader(self.cfg.topo);
        if !self.cfg.prefetch || (!reader && self.binding.is_none()) {
            return self.check();
        }
        // A bound prefetch has the same destructive claim as the next
        // forward. Vote on its admission before any reader starts I/O.
        let _turn = self.binding.as_ref().map(|_| self.collective(py));
        let preparation: PyResult<_> = (|| {
            self.check()?;
            let Some(job) = job.filter(|d| !d.is_empty()) else {
                return Ok(None);
            };
            let logical = required(job, "request_id")?.extract::<String>()?;
            if logical.is_empty() || request::dummy(&logical) {
                return Ok(None);
            }
            let mut plan = Plan::single(&logical)?;
            if let Some(binding) = &self.binding {
                plan.authorize(job.as_any(), binding)?;
            }
            Ok(Some((logical, plan, job)))
        })();
        if self.binding.is_some() {
            let local = preparation
                .as_ref()
                .map(|p| p.as_ref().map(|(_, plan, _)| plan))
                .map_err(|e| e.clone_ref(py));
            self.groups.admit(py, self.cfg.topo, local)?;
        }
        let Some((logical, plan, job)) = preparation? else {
            return Ok(());
        };
        if !reader {
            return Ok(());
        }
        let request = plan.request.clone();
        // Serial scheduling can skip an aborted next request. A completed
        // orphan must not occupy the sole slot indefinitely. Never spawn a
        // second reader while a cancelled get is inside the provider.
        let stale = {
            let mut s = self.state.lock().unwrap();
            s.settle_revocations();
            if s.foreground.contains_key(&request)
                || s.aliases.contains_key(&request)
                || s.poisoned.contains(&request)
                || s.prefetch
                    .as_ref()
                    .is_some_and(|p| s.foreground.contains_key(p.request.as_ref()))
            {
                return Ok(());
            }
            if let Some(p) = s.prefetch.as_mut() {
                if p.request.as_ref() == request || p.consumed {
                    return Ok(());
                }
                if p.running() {
                    // An active consumer may adopt the pending outcome
                    // before it settles. A grant already issued must not
                    // be revoked by a hint for a different request.
                    p.retired = true;
                    let wake = p.lease.displace();
                    self.changed.notify_all();
                    drop(s);
                    if let Some(wake) = wake {
                        wake.notify();
                    }
                    return Ok(());
                }
            }
            s.retire_completed()
        };
        drop(stale);
        if let Some(device) = device {
            if self.cfg.ratio > 0.0 && accelerator(device)? {
                let (free, total) = platform(py)?
                    .call_method1("get_device_memory", (device,))?
                    .extract::<(f64, f64)>()?;
                if total > 0.0 && free / total < self.cfg.ratio {
                    return Ok(());
                }
            }
        }
        let sender = job
            .get_item("kv_sender_info")?
            .filter(|s| !s.is_none())
            .map(|v| v.cast_into::<PyDict>())
            .transpose()?;
        let address = match &plan.admission {
            Some(claim) => claim.address.clone(),
            None => Address::resolve(sender.as_ref(), self.cfg.source)?,
        };
        if address.is_none() && self.cfg.connector.as_deref() != Some("SharedMemoryConnector") {
            return Ok(());
        }
        let owner: Arc<str> = Arc::from(request.as_str());
        let task = Py::new(
            py,
            Task(Mutex::new(Some(Job {
                session: self.clone(),
                owner: owner.clone(),
                plan,
                address,
                device: device.map(|v| v.clone().unbind()),
                end: deadline(self.cfg.timeout)?,
            }))),
        )?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("target", &task)?;
        kwargs.set_item("daemon", false)?;
        kwargs.set_item("name", "omni-kv-prefetch")?;
        let thread = py
            .import("threading")?
            .getattr("Thread")?
            .call((), Some(&kwargs))?;
        {
            let mut s = self.state.lock().unwrap();
            if s.stopped
                || s.closed
                || s.aliases.contains_key(&request)
                || s.prefetch.is_some()
                || s.foreground.contains_key(&request)
                || s.poisoned.contains(&request)
            {
                return Ok(());
            }
            if self.binding.is_some() {
                s.receive_owners.insert(request.clone(), logical);
            }
            s.prefetch = Some(Pending {
                request: owner.clone(),
                lease: Arc::new(ReadLease::default()),
                result: None,
                consumed: false,
                retired: false,
                aborted: false,
            });
            s.prefetched += 1;
        }
        if let Err(e) = thread.call_method0("start") {
            let not_started = task.get().0.lock().unwrap().take();
            if not_started.is_some() {
                let mut s = self.state.lock().unwrap();
                if self.binding.is_some() {
                    s.receive_owners.remove(&request);
                }
                if s.prefetch.as_ref().is_some_and(|p| p.owns(&owner)) {
                    s.prefetch = None;
                    s.prefetched -= 1;
                }
                self.changed.notify_all();
                return Err(e);
            }
        }
        Ok(())
    }

    pub(super) fn wait(&self, py: Python<'_>, timeout: Option<Duration>) -> bool {
        let owner = self
            .state
            .lock()
            .unwrap()
            .prefetch
            .as_ref()
            .map(|p| p.request.clone());
        owner.is_none_or(|owner| self.wait_for(py, &owner, timeout))
    }

    fn wait_for(&self, py: Python<'_>, owner: &Arc<str>, timeout: Option<Duration>) -> bool {
        let start = Instant::now();
        py.detach(|| {
            let mut s = self.state.lock().unwrap();
            while s
                .prefetch
                .as_ref()
                .is_some_and(|p| p.owns(owner) && p.running())
            {
                if let Some(limit) = timeout {
                    let remaining = limit.saturating_sub(start.elapsed());
                    if remaining.is_zero() {
                        return false;
                    }
                    s = self
                        .changed
                        .wait_timeout(s, remaining.min(Duration::from_secs(1)))
                        .unwrap()
                        .0;
                } else {
                    s = self.changed.wait(s).unwrap();
                }
            }
            true
        })
    }

    /// A claimed failure cannot be reclassified as a miss, including on a
    /// concurrent direct receive. The consumer owns the slot before waiting.
    pub(super) fn consume(
        &self,
        py: Python<'_>,
        request: &str,
        end: Option<Duration>,
        device: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Option<Receipt>> {
        let owner = {
            let mut s = self.state.lock().unwrap();
            if s.closed {
                return Err(failed("native KV session is closed"));
            }
            let Some(p) = s
                .prefetch
                .as_mut()
                .filter(|p| p.request.as_ref() == request)
            else {
                if s.poisoned.contains(request) {
                    return Err(failed("KV payload already claimed or terminally invalid"));
                }
                return Ok(None);
            };
            if p.aborted || p.consumed {
                return Err(failed("KV prefetch already being consumed"));
            }
            // Adopt an in-flight or completed outcome without restarting
            // a displaced lease. A clean miss allows foreground fallback.
            p.retired = false;
            p.consumed = true;
            p.request.clone()
        };
        let now = monotonic()?;
        let limit = end.map(|t| t.saturating_sub(now));
        if !self.wait_for(py, &owner, limit) {
            let retired = {
                let mut s = self.state.lock().unwrap();
                if let Some(p) = s.prefetch.as_mut().filter(|p| p.owns(&owner)) {
                    p.retired = true;
                    let wake = p.lease.revoke();
                    self.changed.notify_all();
                    Some((wake, s.retire_completed()))
                } else {
                    None
                }
            };
            if let Some((wake, _stale)) = retired {
                wake.notify();
            }
            return Err(terminal(
                py,
                request,
                "timeout waiting for in-flight KV prefetch",
            ));
        }
        let pending = {
            let mut s = self.state.lock().unwrap();
            if s.closed || s.stopped {
                return Err(failed("native KV prefetch stopped"));
            }
            s.prefetch
                .take_if(|p| p.owns(&owner) && !p.retired && !p.running())
        };
        let mut receipt = pending
            .and_then(|p| p.result)
            .ok_or_else(|| terminal(py, request, "lost prefetch admission"))?
            .map_err(|e| terminal(py, request, e))?;
        if let Some(data) = receipt.0.as_ref() {
            record_stream(py, data.bind(py)).map_err(|e| terminal(py, request, e))?;
            if let Some(device) = device {
                let mut packet = Packet::read(data.bind(py))?;
                for tensor in packet.layers.iter_mut().flatten().flatten() {
                    *tensor = tensor
                        .call_method1("to", (device,))?
                        .call_method0("contiguous")?;
                }
                receipt.0 = Some(packet.into_dict()?.unbind());
            }
        }
        Ok(Some(receipt))
    }

    pub(super) fn stop(&self, py: Python<'_>, close: bool) {
        let mut wake = Vec::new();
        {
            let mut state = self.state.lock().unwrap();
            state.stopped = true;
            state.closed |= close;
            if let Some(p) = &state.prefetch {
                wake.push(p.lease.revoke());
            }
            if close {
                for (stream, token) in std::mem::take(&mut state.outbox) {
                    if self.store_link().is_some() {
                        wake.push(token.generation.revoke());
                        state.store.cancel(&stream);
                    }
                }
                state.receive_owners.clear();
                wake.extend(state.foreground.values().map(|lease| lease.revoke()));
            }
            self.changed.notify_all();
        }
        for waiter in wake {
            waiter.notify();
        }
        if self.wait(py, Some(Duration::from_secs(1))) {
            let stale = self.state.lock().unwrap().retire_completed();
            drop(stale);
        }
    }
}
