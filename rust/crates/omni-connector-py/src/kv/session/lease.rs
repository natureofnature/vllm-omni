// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! A request owns its receive through the last collective, including
//! follower-only work. Cancel invalidates a generation, but cannot let a
//! successor reuse the key while the old reader is still inside the SDK.
use super::*;

pub(super) struct Flight<'a> {
    session: &'a Session,
    pub request: String,
    lease: Arc<ReadLease>,
    aliases: Vec<String>,
    settled: bool,
    store_ticket: Option<store::Retry>,
    retry: bool,
}

impl State {
    /// An aborted caller can return before its provider reports a miss.
    /// Retain a provisional fence only through actual settlement. Once
    /// revoked, a lease cannot acquire new grants.
    pub(super) fn settle_revocations(&mut self) {
        self.unsettled.retain(|id, lease| {
            if lease.outstanding() {
                return true;
            }
            if !lease.issued() {
                self.poisoned.remove(id);
            }
            false
        });
    }
}

impl Session {
    pub(super) fn begin(&self, request: &str) -> PyResult<Flight<'_>> {
        self.begin_owned(request, None)
    }
    pub(super) fn begin_owned(&self, request: &str, owner: Option<&str>) -> PyResult<Flight<'_>> {
        let mut s = self.state.lock().unwrap();
        s.settle_revocations();
        if s.closed {
            return Err(failed("native KV session is closed"));
        }
        if s.foreground.contains_key(request) || s.aliases.contains_key(request) {
            return Err(failed("concurrent foreground KV receive"));
        }
        // Reject before constructing a Flight. Its destructor must never
        // reinsert a provisional fence that another thread just settled.
        if s.poisoned.contains(request) {
            return Err(failed("KV payload already claimed or terminally invalid"));
        }
        let lease = Arc::new(ReadLease::default());
        // Mark adoption under the admission lock. A fast completion
        // before consume() must not retire a live consumer's payload.
        if let Some(p) = s
            .prefetch
            .as_mut()
            .filter(|p| p.request.as_ref() == request && !p.aborted && !p.consumed)
        {
            p.lease.adopt();
            p.retired = false;
        }
        s.foreground.insert(request.to_owned(), lease.clone());
        if let Some(owner) = owner {
            s.receive_owners
                .insert(request.to_owned(), owner.to_owned());
        }
        Ok(Flight {
            session: self,
            request: request.to_owned(),
            lease,
            aliases: Vec::new(),
            settled: false,
            store_ticket: None,
            retry: false,
        })
    }

    pub(super) fn abort(&self, ids: &HashSet<String>) {
        let mut wake = Vec::new();
        let stale = {
            let mut s = self.state.lock().unwrap();
            s.settle_revocations();
            s.stage.abort(ids);
            if self.cfg.recv && self.store_link().is_some() {
                s.store.abort_retries(ids);
            }
            if self.cfg.send && self.store_link().is_some() {
                let State { outbox, store, .. } = &mut *s;
                for (stream, token) in outbox {
                    if ids.contains(&token.owner) || ids.contains(stream) {
                        wake.push(token.generation.revoke());
                        store.cancel(stream);
                    }
                }
            }
            let admitted: HashSet<String>;
            let ids = if self.binding.is_some() && self.cfg.recv {
                admitted = s
                    .receive_owners
                    .iter()
                    .filter(|(_, owner)| ids.contains(owner.as_str()))
                    .map(|(key, _)| key.clone())
                    .collect();
                s.receive_owners.retain(|key, _| !admitted.contains(key));
                &admitted
            } else {
                ids
            };
            s.failed_sends
                .retain(|_, local| local.as_ref().is_none_or(|id| !ids.contains(id)));
            for id in ids {
                s.poisoned.remove(id);
                s.unsettled.remove(id);
                // A transaction owns the whole sample and companion set.
                // Match both the local request and every active wire ID.
                if let Some(lease) = s.foreground.get(id).or_else(|| s.aliases.get(id)) {
                    let first = !lease.revoked();
                    wake.push(lease.revoke());
                    // An explicit abort of the primary allows a new
                    // generation. Aborting only a sibling after a grant
                    // leaves a partially consumed primary fenced.
                    if first && lease.issued() && s.aliases.contains_key(id) {
                        if let Some(primary) = s.foreground.iter().find_map(|(request, owner)| {
                            (Arc::ptr_eq(lease, owner) && !ids.contains(request))
                                .then(|| request.clone())
                        }) {
                            let revoked = lease.clone();
                            s.unsettled.insert(primary.clone(), revoked);
                            s.poisoned.insert(primary);
                        }
                    }
                }
            }
            let remove = if let Some(p) = s
                .prefetch
                .as_mut()
                .filter(|p| ids.contains(p.request.as_ref()))
            {
                p.retired = true;
                p.aborted = true;
                wake.push(p.lease.revoke());
                !p.running()
            } else {
                false
            };
            self.changed.notify_all();
            if remove {
                s.prefetch.take()
            } else {
                None
            }
        };
        for waiter in wake {
            waiter.notify();
        }
        drop(stale);
    }
}

impl Flight<'_> {
    pub fn admit_store(&mut self, plan: &Plan) -> PyResult<()> {
        let Some(link) = self.session.store_link() else {
            return Ok(());
        };
        let claim = plan
            .admission
            .as_ref()
            .ok_or_else(|| invalid("missing Store cache ticket"))?;
        let token = self
            .session
            .state
            .lock()
            .unwrap()
            .store
            .read(link, &plan.ids, claim)?;
        self.store_ticket = Some(token);
        Ok(())
    }

    pub fn store_miss(&mut self) {
        self.retry = self.store_ticket.is_some() && !self.lease.issued();
    }

    /// Keep the companion and sample IDs reserved through attachment and
    /// the last collective, including on ranks which never call fetch().
    pub fn bind(&mut self, ids: &[String]) -> PyResult<()> {
        let aliases: Vec<_> = ids
            .iter()
            .filter(|id| id.as_str() != self.request)
            .cloned()
            .collect();
        if aliases.is_empty() {
            return Ok(());
        }
        let mut state = self.session.state.lock().unwrap();
        if aliases.iter().any(|id| {
            state.foreground.contains_key(id)
                || state.aliases.contains_key(id)
                || state
                    .prefetch
                    .as_ref()
                    .is_some_and(|p| p.request.as_ref() == id)
        }) {
            return Err(failed("concurrent receive of the same KV stream"));
        }
        state
            .aliases
            .extend(aliases.iter().map(|id| (id.clone(), self.lease.clone())));
        self.aliases = aliases;
        Ok(())
    }

    pub fn check(&self) -> PyResult<()> {
        let s = self.session.state.lock().unwrap();
        if s.closed
            || self.lease.revoked()
            || !s
                .foreground
                .get(&self.request)
                .is_some_and(|l| Arc::ptr_eq(l, &self.lease))
        {
            return Err(failed("native KV receive cancelled or session closed"));
        }
        if s.poisoned.contains(&self.request) {
            return Err(failed("KV payload already claimed or terminally invalid"));
        }
        Ok(())
    }
    pub fn settle(&mut self) {
        self.settled = true;
    }
}

impl Drop for Flight<'_> {
    fn drop(&mut self) {
        let mut s = self.session.state.lock().unwrap();
        if let Some(token) = &self.store_ticket {
            let aborted = self.lease.revoked() || s.closed;
            for key in std::iter::once(&self.request).chain(self.aliases.iter()) {
                s.store
                    .finish_read(key, aborted, self.settled, self.retry.then_some(token));
            }
        }
        for id in &self.aliases {
            s.aliases.remove(id);
        }
        if s.foreground
            .remove(&self.request)
            .is_some_and(|l| Arc::ptr_eq(&l, &self.lease))
            && !self.lease.revoked()
            && !self.settled
            && self.session.store_link().is_none()
            && !s.closed
        {
            s.poisoned.insert(self.request.to_owned());
        } else {
            s.receive_owners.remove(&self.request);
        }
        self.session.changed.notify_all();
    }
}
