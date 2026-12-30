// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Sequencing for a single output pump. A reservation occupies its place
//! before the host copy begins. Materializers may complete in any order, but
//! only the pump consumes commands, including terminal and segment commands.
//! The owner protects this state externally and performs I/O after unlocking.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

/// A wire stream and its endpoint-issued generation. Client request ids can
/// be reused while a previous copy, encode or delivery is still outstanding.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Epoch {
    pub request: Arc<str>,
    pub stream: Arc<str>,
    pub id: u64,
}

struct Live {
    epoch: Epoch,
    closing: bool,
    claimed: bool,
    resumable_seen: bool,
    revision: u64,
    segment: Option<(bool, Option<i64>)>,
}

pub enum Registration {
    Replace,
    ReplayPrefill,
    Unchanged,
    TerminalClaimed,
}

struct Reservation<P> {
    token: u64,
    requests: Vec<String>,
    owners: Vec<Option<Epoch>>,
    payload: Option<P>,
}

enum Entry<P, C> {
    Reserved(Reservation<P>),
    Control(C),
}

/// Deliver an entire runner cohort or a control command to the pump. A
/// missing owner occupies its original row but must never be processed.
pub enum Work<P, C> {
    Batch(Vec<Option<Epoch>>, P),
    Control(C),
    Retire(Epoch),
}

pub struct Order<P, C> {
    active: HashMap<Arc<str>, Live>,
    queue: VecDeque<Entry<P, C>>,
    retiring: VecDeque<Epoch>,
    next: u64,
    capacity: usize,
    reserved: usize,
}

impl<P, C> Order<P, C> {
    pub fn new(capacity: usize) -> Self {
        assert!(capacity > 0);
        Self {
            active: HashMap::new(),
            queue: VecDeque::new(),
            retiring: VecDeque::new(),
            next: 0,
            capacity,
            reserved: 0,
        }
    }

    pub fn active(&self) -> impl Iterator<Item = &Epoch> {
        self.active.values().map(|live| &live.epoch)
    }

    pub fn outstanding(&self) -> impl Iterator<Item = &Epoch> {
        self.active().chain(self.retiring.iter())
    }

    pub fn current(&self, request: &str) -> Option<&Epoch> {
        self.active.get(request).map(|live| &live.epoch)
    }

    pub fn matches(&self, epoch: &Epoch) -> bool {
        self.current(&epoch.request) == Some(epoch)
    }

    /// The caller must cancel and invalidate a different active generation
    /// before activating its successor.
    pub fn open(&mut self, epoch: Epoch) -> bool {
        use std::collections::hash_map::Entry;
        match self.active.entry(epoch.request.clone()) {
            Entry::Vacant(slot) => {
                slot.insert(Live {
                    epoch,
                    closing: false,
                    claimed: false,
                    resumable_seen: false,
                    revision: 0,
                    segment: None,
                });
                true
            }
            Entry::Occupied(_) => false,
        }
    }

    /// Resolve segment identity synchronously at admission. A pending
    /// terminal belongs to the old segment, even if the same wire stream is
    /// reused before its queued command reaches the output pump.
    pub fn register_segment(
        &mut self,
        epoch: &Epoch,
        resumable: bool,
        generation: Option<i64>,
        replay: bool,
    ) -> Registration {
        let Some(live) = self
            .active
            .get_mut(&epoch.request)
            .filter(|live| live.epoch == *epoch)
        else {
            return Registration::Unchanged;
        };
        if live.claimed {
            return Registration::TerminalClaimed;
        }
        if let Some((prior_resumable, prior_generation)) = live.segment {
            if !(prior_resumable || resumable) || prior_generation == generation {
                return if prior_resumable && replay {
                    Registration::ReplayPrefill
                } else {
                    Registration::Unchanged
                };
            }
            live.closing = false;
        }
        live.segment = Some((resumable, generation));
        live.resumable_seen |= resumable;
        Registration::Replace
    }

    pub fn terminal(&mut self, request: &str) -> Option<(Epoch, u64)> {
        let live = self.active.get_mut(request)?;
        if live.closing {
            return None;
        }
        live.closing = true;
        live.revision = live.revision.wrapping_add(1);
        Some((live.epoch.clone(), live.revision))
    }

    pub fn terminal_matches(&self, epoch: &Epoch, revision: u64) -> bool {
        self.active.get(&epoch.request).is_some_and(|live| {
            live.epoch == *epoch && live.closing && !live.claimed && live.revision == revision
        })
    }

    /// Include a terminal already claimed by the pump. Its disposition is
    /// final only after the publication/inline decision and retirement.
    pub fn closing(&self, request: &str) -> Option<(&Epoch, u64)> {
        let live = self.active.get(request)?;
        live.closing.then_some((&live.epoch, live.revision))
    }

    /// Once EOF can reach the wire, admitting another segment on this
    /// stream would let terminal cleanup remove a newly accepted generation.
    /// None denotes an explicit, final scheduler commit on a sticky stream.
    pub fn claim_terminal(&mut self, epoch: &Epoch, revision: Option<u64>) -> bool {
        let Some(live) = self.active.get_mut(&epoch.request) else {
            return false;
        };
        if live.epoch != *epoch || live.claimed {
            return false;
        }
        match revision {
            Some(expected) if !live.closing || live.revision != expected => return false,
            None if !live.resumable_seen => return false,
            _ => {}
        }
        live.closing = true;
        live.claimed = true;
        true
    }

    pub fn reopen(&mut self, epoch: &Epoch) -> bool {
        if let Some(live) = self.active.get_mut(&epoch.request) {
            if live.epoch == *epoch && !live.claimed {
                live.closing = false;
                return true;
            }
        }
        false
    }

    /// Finish after delivery, never releasing an accidentally reused id.
    pub fn finish(&mut self, epoch: &Epoch) -> bool {
        if self.matches(epoch) {
            self.active.remove(&epoch.request);
            true
        } else {
            false
        }
    }

    /// Cancel admission immediately, but postpone epoch retirement until the
    /// pump has returned from any in-progress build, encode or delivery.
    pub fn invalidate(&mut self, epoch: &Epoch) {
        if self.finish(epoch) {
            self.retiring.push_back(epoch.clone());
        }
    }

    pub fn command(&mut self, command: C) {
        self.queue.push_back(Entry::Control(command));
    }

    /// Synchronous full-payload senders may reach a live, unresolved host
    /// copy unrelated to their terminal. Recompute the terminal's earlier
    /// dependencies at each blocked head: abort and replacement can remove a
    /// peer without releasing a shared batch. Move only the first eligible
    /// entry, keeping every cohort and every live stream in order.
    pub fn pop_terminal(
        &mut self,
        owners: impl Fn(&C, &Self, &mut Vec<u64>) -> bool,
    ) -> Option<Work<P, C>> {
        if let Some(work) = self.pop() {
            return Some(work);
        }
        let mut ids = Vec::new();
        let first = self.queue.iter().enumerate().find_map(|(index, entry)| {
            let Entry::Control(control) = entry else {
                return None;
            };
            ids.clear();
            if !owners(control, self, &mut ids) || ids.is_empty() {
                return None;
            }
            let mut needed: HashSet<_> = ids.drain(..).collect();
            let mut first = index;
            for (idx, prior) in self.queue.iter().enumerate().take(index).rev() {
                ids.clear();
                match prior {
                    Entry::Reserved(batch) => ids.extend(
                        batch
                            .owners
                            .iter()
                            .flatten()
                            .filter(|e| self.matches(e))
                            .map(|e| e.id),
                    ),
                    Entry::Control(c) => {
                        owners(c, self, &mut ids);
                    }
                }
                if ids.iter().any(|id| needed.contains(id)) {
                    if matches!(prior, Entry::Reserved(batch) if batch.payload.is_none()) {
                        return None;
                    }
                    needed.extend(ids.iter().copied());
                    first = idx;
                }
            }
            Some(first)
        })?;
        let entry = self.queue.remove(first)?;
        self.queue.push_front(entry);
        self.pop()
    }

    pub fn full(&self) -> bool {
        self.reserved >= self.capacity
    }

    pub fn pending(&self) -> usize {
        self.queue.len() + self.retiring.len()
    }

    pub fn reserved(&self) -> usize {
        self.reserved
    }

    /// Returns zero for warmup or an entirely retired batch, which never
    /// needs a hold. Capacity counts queued outputs including unresolved host
    /// copies. Control commands take no output credit, so cancellation cannot
    /// be trapped behind a full queue.
    pub fn reserve(&mut self, requests: Vec<String>) -> Result<u64, &'static str> {
        let owners = self.snapshot(&requests);
        self.reserve_snapshot(requests, owners)
    }

    pub fn snapshot(&self, requests: &[String]) -> Vec<Option<Epoch>> {
        requests
            .iter()
            .map(|request| {
                self.active
                    .get(request.as_str())
                    .filter(|live| !live.closing)
                    .map(|live| live.epoch.clone())
            })
            .collect()
    }

    /// Pin before a blocking wait for capacity, then exclude rows retired
    /// while sleeping. No successor can inherit another cohort's hold.
    pub fn reserve_snapshot(
        &mut self,
        requests: Vec<String>,
        mut owners: Vec<Option<Epoch>>,
    ) -> Result<u64, &'static str> {
        if owners.len() != requests.len() {
            return Err("mismatched reservation snapshot");
        }
        for (owner, req) in owners.iter_mut().zip(&requests) {
            if !self
                .active
                .get(req.as_str())
                .is_some_and(|live| !live.closing && owner.as_ref() == Some(&live.epoch))
            {
                *owner = None;
            }
        }
        if owners.iter().all(Option::is_none) {
            return Ok(0);
        }
        if self.full() {
            return Err("producer output queue is full");
        }
        self.next = self.next.checked_add(1).ok_or("producer token exhausted")?;
        self.queue.push_back(Entry::Reserved(Reservation {
            token: self.next,
            requests,
            owners,
            payload: None,
        }));
        self.reserved += 1;
        Ok(self.next)
    }

    fn owns_live_row(&self, reservation: &Reservation<P>) -> bool {
        reservation
            .owners
            .iter()
            .flatten()
            .any(|owner| self.matches(owner))
    }

    /// Failure callbacks may race successful completion, abort or teardown.
    /// Only a still-live, unresolved reservation can newly fail the pump.
    pub fn unresolved(&self, token: u64) -> bool {
        self.queue.iter().any(|entry| {
            matches!(entry, Entry::Reserved(r) if r.token == token && r.payload.is_none() && self.owns_live_row(r))
        })
    }

    /// Leave unused payloads with the caller for destruction after unlocking.
    pub fn publish(
        &mut self,
        token: u64,
        requests: &[String],
        payload: &mut Option<P>,
    ) -> Result<bool, &'static str> {
        if token > self.next {
            return Err("unknown output reservation");
        }
        let slot = self.queue.iter_mut().find_map(|entry| match entry {
            Entry::Reserved(slot) if slot.token == token => Some(slot),
            _ => None,
        });
        let Some(slot) = slot else {
            // A late materialization from a retired request cannot settle
            // the current generation or create a new queue entry.
            return Ok(false);
        };
        if slot.requests != requests {
            return Err("output rows do not match reservation");
        }
        if slot.payload.is_some() {
            return Err("output reservation already materialized");
        }
        slot.payload = payload.take();
        Ok(true)
    }

    pub fn pop(&mut self) -> Option<Work<P, C>> {
        if let Some(epoch) = self.retiring.pop_front() {
            return Some(Work::Retire(epoch));
        }
        self.pop_queued()
    }

    /// A window can still own the last operation of a withdrawn epoch.
    /// Keep it in outstanding() until that operation is actually settled.
    pub fn retiring(&self) -> impl Iterator<Item = &Epoch> {
        self.retiring.iter()
    }

    pub fn settled(&mut self, epoch: &Epoch) {
        if !self.finish(epoch) {
            self.retiring.retain(|entry| entry != epoch);
        }
    }

    /// Like pop(), but the caller coordinates retirement with its open IDs.
    pub fn pop_queued(&mut self) -> Option<Work<P, C>> {
        loop {
            match self.queue.front()? {
                Entry::Reserved(r) if r.payload.is_none() && self.owns_live_row(r) => return None,
                _ => {}
            }
            match self.queue.pop_front()? {
                Entry::Control(c) => return Some(Work::Control(c)),
                Entry::Reserved(mut slot) => {
                    self.reserved -= 1;
                    if let Some(payload) = slot.payload {
                        for owner in &mut slot.owners {
                            if owner.as_ref().is_some_and(|epoch| !self.matches(epoch)) {
                                *owner = None;
                            }
                        }
                        return Some(Work::Batch(slot.owners, payload));
                    }
                }
            }
        }
    }
}

#[derive(Default)]
pub struct StopRules {
    pub ids: HashSet<i64>,
    pub minimum: usize,
    pub maximum: Option<usize>,
}

/// The output worker can run ahead of scheduler EOS consumption. Preserve
/// the terminating step's input rows while fencing every later forward.
#[derive(Default)]
pub struct History {
    pub ids: Vec<i64>,
    pub stopped: bool,
}

impl History {
    pub fn accept(&mut self, sampled: &mut Vec<i64>, rules: &StopRules, resumable: bool) -> bool {
        if self.stopped && !resumable {
            sampled.clear();
            return false;
        }
        for (i, &token) in sampled.iter().enumerate() {
            self.ids.push(token);
            if !resumable
                && ((self.ids.len() >= rules.minimum && rules.ids.contains(&token))
                    || rules.maximum.is_some_and(|n| self.ids.len() >= n))
            {
                self.stopped = true;
                sampled.truncate(i + 1);
                break;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn owner(name: &str, id: u64) -> Epoch {
        Epoch {
            request: name.into(),
            stream: format!("stream{id}").into(),
            id,
        }
    }

    fn pair() -> Order<i32, &'static str> {
        let mut order = Order::new(2);
        assert!(order.open(owner("r", 1)));
        assert!(order.open(owner("s", 2)));
        order
    }

    #[test]
    fn same_stream_replay_does_not_reopen_or_revive_an_old_terminal() {
        let mut order = pair();
        let epoch = owner("r", 1);
        assert!(matches!(
            order.register_segment(&epoch, true, Some(0), false),
            Registration::Replace
        ));
        let (_, first) = order.terminal("r").unwrap();
        assert!(matches!(
            order.register_segment(&epoch, true, Some(0), true),
            Registration::ReplayPrefill
        ));
        assert_eq!(order.reserve(vec!["r".into()]), Ok(0));
        assert!(order.terminal_matches(&epoch, first));
        assert!(matches!(
            order.register_segment(&epoch, false, Some(1), true),
            Registration::Replace
        ));
        assert_ne!(order.reserve(vec!["r".into()]), Ok(0));
        let (_, last) = order.terminal("r").unwrap();
        assert!(!order.terminal_matches(&epoch, first));
        assert!(order.terminal_matches(&epoch, last));
        assert!(order.claim_terminal(&epoch, Some(last)));
        assert!(!order.reopen(&epoch));
        assert!(matches!(
            order.register_segment(&epoch, true, Some(2), false),
            Registration::TerminalClaimed
        ));
        assert_eq!(order.reserve(vec!["r".into()]), Ok(0));
        assert!(order.finish(&epoch));
    }

    #[test]
    fn synchronous_terminal_keeps_transitive_cohort_dependencies() {
        let mut order = Order::<u32, u64>::new(5);
        for (request, id) in [("a", 1), ("b", 2), ("c", 3), ("d", 4)] {
            assert!(order.open(owner(request, id)));
        }
        let mut put = |row: &[&str], data| {
            let ids: Vec<_> = row.iter().map(|s| s.to_string()).collect();
            let key = order.reserve(ids.clone()).unwrap();
            if data != 0 {
                order.publish(key, &ids, &mut Some(data)).unwrap();
            }
            key
        };
        let unrelated = put(&["d"], 0);
        let blocked = put(&["c"], 0);
        put(&["b", "c"], 2);
        put(&["a", "b"], 3);
        put(&["b"], 4);
        order.command(1);
        fn owners(epoch: &u64, _: &Order<u32, u64>, ids: &mut Vec<u64>) -> bool {
            ids.push(*epoch);
            true
        }
        assert!(order.pop_terminal(owners).is_none());
        order.publish(blocked, &["c".into()], &mut Some(1)).unwrap();
        for expected in 1..=3 {
            assert!(
                matches!(order.pop_terminal(owners), Some(Work::Batch(_, data)) if data == expected)
            );
        }
        assert!(matches!(order.pop_terminal(owners), Some(Work::Control(1))));
        assert!(order.pop_terminal(owners).is_none());
        order
            .publish(unrelated, &["d".into()], &mut Some(5))
            .unwrap();
        assert!(matches!(order.pop(), Some(Work::Batch(_, 5))));
        assert!(matches!(order.pop(), Some(Work::Batch(_, 4))));
    }

    #[test]
    fn terminal_cannot_overtake_reordered_host_copies() {
        let mut order = pair();
        let rows = vec!["r".to_string()];
        let first = order.reserve(rows.clone()).unwrap();
        let second = order.reserve(rows.clone()).unwrap();
        assert!(order.full());
        assert!(order.reserve(rows.clone()).is_err());
        assert!(order.terminal("r").is_some());
        assert!(order.terminal("r").is_none());
        order.command("terminal");
        assert_eq!(order.reserve(rows.clone()), Ok(0));
        order.publish(second, &rows, &mut Some(20)).unwrap();
        assert!(order.pop().is_none());
        order.publish(first, &rows, &mut Some(10)).unwrap();
        assert!(matches!(order.pop(), Some(Work::Batch(_, 10))));
        assert!(matches!(order.pop(), Some(Work::Batch(_, 20))));
        assert!(matches!(order.pop(), Some(Work::Control("terminal"))));
        assert_eq!(order.pending(), 0);
        assert_eq!(order.reserved(), 0);
    }

    #[test]
    fn mixed_batch_drops_cancelled_row_and_keeps_sibling_in_place() {
        let mut order = pair();
        let requests = vec!["r".to_string(), "s".to_string()];
        let token = order.reserve(requests.clone()).unwrap();
        order.invalidate(&owner("r", 1));
        assert!(order.open(owner("r", 3)));
        assert!(!order.finish(&owner("r", 1)));
        assert!(order.matches(&owner("r", 3)));
        assert!(order.unresolved(token));
        assert!(matches!(order.pop(), Some(Work::Retire(old)) if old.id == 1));
        assert!(order.pop().is_none());
        order.publish(token, &requests, &mut Some(12)).unwrap();
        assert!(!order.unresolved(token));
        let Some(Work::Batch(owners, 12)) = order.pop() else {
            panic!()
        };
        assert_eq!(owners, [None, Some(owner("s", 2))]);
    }

    #[test]
    fn late_failure_and_materialization_cannot_release_successor() {
        let mut order = pair();
        let rows = vec!["r".to_string()];
        let token = order.reserve(rows.clone()).unwrap();
        order.invalidate(&owner("r", 1));
        assert!(!order.unresolved(token));
        assert!(order.open(owner("r", 3)));
        let next = order.reserve(rows.clone()).unwrap();
        assert!(matches!(order.pop(), Some(Work::Retire(_))));
        assert!(order.pop().is_none());
        assert_eq!(order.reserved(), 1);
        assert!(!order.publish(token, &rows, &mut Some(1)).unwrap());
        assert!(order.unresolved(next));
        assert!(order.publish(next, &["s".into()], &mut Some(2)).is_err());
        assert!(order.publish(next, &rows, &mut Some(3)).unwrap());
        assert!(order.publish(next, &rows, &mut Some(4)).is_err());
        assert!(matches!(order.pop(), Some(Work::Batch(_, 3))));
        assert!(!order.unresolved(next));
    }

    #[test]
    fn stop_and_length_limits_fence_only_nonresumable_steps() {
        let rules = StopRules {
            ids: [9].into(),
            minimum: 2,
            maximum: Some(3),
        };
        for (delta, expected) in [
            (vec![9, 9, 3], vec![9, 9]),
            (vec![1, 2, 3, 4], vec![1, 2, 3]),
        ] {
            let mut kept = delta.clone();
            let mut history = History::default();
            assert!(history.accept(&mut kept, &rules, false));
            assert_eq!(kept, expected);
            assert!(!history.accept(&mut vec![4], &rules, false));
            assert_eq!(history.ids, expected);
            let mut speech = History::default();
            assert!(speech.accept(&mut delta.clone(), &rules, true));
            assert_eq!(speech.ids, delta);
        }
    }
}
