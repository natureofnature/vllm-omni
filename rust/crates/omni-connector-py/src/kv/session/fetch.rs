// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! A receive owns every rank, sample and companion in a single transaction.
//! It may report a clean miss only before the first claim. Pending SDK
//! requests are abandoned on every exit, including decode/device errors.
use super::*;

struct Slot<'py> {
    key: String,
    id: usize,
    metadata: Option<Bound<'py, PyDict>>,
    shard: Option<Packet<'py>>,
    attempted: bool,
}

struct Reads<'a, 'py> {
    py: Python<'py>,
    session: &'a Session,
    slots: Vec<Slot<'py>>,
    lease: Arc<ReadLease>,
}

impl Drop for Reads<'_, '_> {
    fn drop(&mut self) {
        if let Some(endpoint) = &self.session.endpoint {
            for slot in &self.slots {
                if slot.attempted && slot.shard.is_none() {
                    endpoint.get().abandon_kv(&slot.key, &self.lease);
                }
            }
        }
    }
}

impl Session {
    pub(super) fn fetch<'py>(
        &self,
        py: Python<'py>,
        plan: &Plan,
        device: Option<&Bound<'py, PyAny>>,
        addr: Option<Address>,
        end: Duration,
        background: Option<&Arc<str>>,
    ) -> PyResult<Option<Batch<'py>>> {
        let (from, to) = self.cfg.edge()?;
        let mut slots = Vec::new();
        for (id, name) in plan.ids.iter().enumerate() {
            for (key, rank) in self.cfg.topo.recv_keys(name, &from, &to).map_err(invalid)? {
                let metadata = addr
                    .as_ref()
                    .map(|a| a.metadata(py, rank.unwrap_or(0)))
                    .transpose()?;
                slots.push(Slot {
                    key,
                    id,
                    metadata,
                    shard: None,
                    attempted: false,
                });
            }
        }
        let lease = {
            let s = self.state.lock().unwrap();
            if s.cancelled(background, &plan.request) {
                if background.is_some() {
                    return Ok(None);
                }
                return Err(failed("KV receive cancelled"));
            }
            if background.is_none()
                && s.prefetch
                    .as_ref()
                    .is_some_and(|p| p.request.as_ref() == plan.request)
            {
                return Err(failed("concurrent receive of the same KV stream"));
            }
            match background {
                Some(_) => s.prefetch.as_ref().map(|p| &p.lease),
                None => s.foreground.get(&plan.request),
            }
            .cloned()
            .ok_or_else(|| failed("missing KV read lease"))?
        };
        let mut reads = Reads {
            py,
            session: self,
            slots,
            lease,
        };
        let result = reads.poll(plan, device, (&from, &to), end, background);
        match result {
            Err(e) => {
                self.state.lock().unwrap().errors += 1;
                Err(terminal(py, &plan.ids[0], e))
            }
            Ok(None) => {
                self.state.lock().unwrap().misses += 1;
                Ok(None)
            }
            Ok(v) => Ok(v),
        }
    }

    pub(super) fn one(
        &self,
        py: Python<'_>,
        id: &str,
        device: Option<&Bound<'_, PyAny>>,
        sender_info: Option<&Bound<'_, PyDict>>,
        end: Duration,
    ) -> PyResult<Receipt> {
        let plan = Plan::single(id)?;
        if let Some(result @ (Some(_), _)) = self.consume(py, id, Some(end), device)? {
            return Ok(result);
        }
        let addr = self.address(sender_info)?;
        let result = self.fetch(py, &plan, device, addr, end, None)?;
        Batch::receipt(result)
    }
}

impl<'py> Reads<'_, 'py> {
    fn poll(
        &mut self,
        plan: &Plan,
        device: Option<&Bound<'py, PyAny>>,
        edge: (&str, &str),
        mut end: Duration,
        background: Option<&Arc<str>>,
    ) -> PyResult<Option<Batch<'py>>> {
        let endpoint = self.session.endpoint()?;
        let py = self.py;
        let mut remaining = self.slots.len();
        let mut bytes = 0usize;
        let mut wait = Duration::from_millis(1);
        let mut error = None;
        let poll_once = end.is_zero();
        while remaining > 0 {
            for slot in &mut self.slots {
                if slot.shard.is_some() {
                    continue;
                }
                if let Err(cancel) = self.session.check_read(background, &plan.request) {
                    // A cancelled initial probe is a miss only when no
                    // shard was consumed and the provider reported no
                    // terminal error. A racing claim always wins.
                    return if background.is_some()
                        && remaining == self.slots.len()
                        && error.is_none()
                    {
                        Ok(None)
                    } else {
                        Err(error.unwrap_or(cancel))
                    };
                }
                if !poll_once && monotonic()? >= end {
                    break;
                }
                slot.attempted = true;
                match endpoint.read_object(
                    py,
                    &slot.key,
                    Some(edge),
                    slot.metadata.as_ref(),
                    if poll_once
                        && self.session.cfg.connector.as_deref() == Some("SharedMemoryConnector")
                    {
                        None // SHM claim is a nonblocking try-lock.
                    } else {
                        Some(end.as_secs_f64())
                    },
                    Some(&self.lease),
                ) {
                    Ok(None) => continue,
                    Err(e) => {
                        error.get_or_insert(e);
                        continue;
                    }
                    Ok(Some((data, n))) => {
                        slot.attempted = false;
                        remaining -= 1;
                        self.session.state.lock().unwrap().claimed += 1;
                        bytes = bytes
                            .checked_add(n)
                            .ok_or_else(|| invalid("KV byte count overflow"))?;
                        let frame = data.bind(py);
                        if endpoint.owns_kv_tensors() {
                            // Object framing can add bytes, but a KV frame
                            // may never exceed the registered read extent.
                            let length = if let Ok(b) = frame.cast::<PyBytes>() {
                                b.as_bytes().len()
                            } else if frame.is_instance(&py.import("torch")?.getattr("Tensor")?)? {
                                frame.call_method0("numel")?.extract::<usize>()?
                            } else {
                                return Err(invalid("expected packed KV bytes or tensor"));
                            };
                            if length > n {
                                return Err(invalid("KV frame exceeds registered length"));
                            }
                        }
                        let decoded = if let Some(link) = self.session.store_link() {
                            self.session.state.lock().unwrap().store.charge(link, n)?;
                            let packet = store::decode(frame, &slot.key, link, plan)?;
                            // Earlier source expiry limits all sibling probes.
                            if let Some(expiry) =
                                plan.admission.as_ref().and_then(|a| a.expires.get())
                            {
                                end = end.min(expiry);
                            }
                            Ok(packet)
                        } else {
                            wire::decode(frame)
                        }
                        .and_then(|p| {
                            if p.request != plan.ids[slot.id] {
                                return Err(invalid("KV request ID mismatch"));
                            }
                            #[cfg(feature = "control-zmq")]
                            if let Some(pair) = endpoint.cache_pair() {
                                pair.validate(&p.layers, &p.metadata)?;
                            }
                            Ok(p)
                        });
                        match decoded {
                            Ok(packet) => {
                                self.session.state.lock().unwrap().decoded += 1;
                                slot.shard = Some(packet);
                            }
                            Err(e) => {
                                error.get_or_insert(e);
                            }
                        }
                    }
                }
            }
            if let Some(e) = error.take() {
                return Err(e);
            }
            let now = monotonic()?;
            if remaining > 0 && now >= end {
                return if remaining == self.slots.len() {
                    Ok(None)
                } else {
                    Err(failed(format!(
                        "KV deadline expired after claims, {remaining} missing"
                    )))
                };
            }
            if remaining > 0 {
                let interval = wait.min(end - now);
                let request = plan.request.as_str();
                py.detach(|| {
                    let guard = self.session.state.lock().unwrap();
                    if !guard.cancelled(background, request) {
                        drop(self.session.changed.wait_timeout(guard, interval).unwrap());
                    }
                });
                wait = (wait * 2).min(Duration::from_millis(20));
            }
        }
        let mut by_id = vec![Vec::new(); plan.ids.len()];
        for slot in &mut self.slots {
            by_id[slot.id].push(
                slot.shard
                    .take()
                    .ok_or_else(|| failed("incomplete KV shard set"))?,
            );
        }
        let mut entries = Vec::with_capacity(by_id.len());
        for shards in by_id {
            let mut packet = packet::assemble(self.session.cfg.topo, shards)?;
            if let Some(device) = device {
                for slot in packet.layers.iter_mut().flatten().flatten() {
                    *slot = slot
                        .call_method1("to", (device,))?
                        .call_method0("contiguous")?;
                }
            }
            entries.push(packet);
        }
        self.session.check_read(background, &plan.request)?;
        // The last claim is irrevocable. Local assembly may legitimately
        // complete after the discovery deadline.
        Ok(Some(Batch {
            entries,
            primary: plan.primary,
            roles: plan.roles.clone(),
            active: None,
            bytes,
        }))
    }
}

impl Session {
    fn check_read(&self, background: Option<&Arc<str>>, request: &str) -> PyResult<()> {
        let s = self.state.lock().unwrap();
        if s.cancelled(background, request) {
            Err(failed("KV receive cancelled"))
        } else {
            Ok(())
        }
    }
}

impl State {
    fn cancelled(&self, background: Option<&Arc<str>>, request: &str) -> bool {
        self.closed
            || match background {
                None => self
                    .foreground
                    .get(request)
                    .is_none_or(|lease| lease.revoked()),
                Some(owner) => {
                    self.stopped
                        || self
                            .prefetch
                            .as_ref()
                            .is_none_or(|p| !p.owns(owner) || p.lease.revoked())
                }
            }
    }
}
