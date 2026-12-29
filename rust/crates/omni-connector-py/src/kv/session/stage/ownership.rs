// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! One holder per request across handles borrowing the same KV endpoint.
//! Cancellation cannot release a slot while its callback is still live.
use super::*;

#[derive(PartialEq)]
pub(super) enum Phase {
    Active,
    Voting,
    Cancelled,
}

#[derive(Default)]
pub(in crate::kv::session) struct Ownership {
    pub(super) active: HashMap<String, Phase>,
    pub(super) failed: HashMap<String, HashSet<Option<String>>>,
    pub(super) uncertain: HashMap<String, String>,
}

impl Ownership {
    pub(in crate::kv::session) fn abort(&mut self, ids: &HashSet<String>) {
        for id in ids {
            if let Some(phase) = self.active.get_mut(id) {
                if *phase == Phase::Active {
                    *phase = Phase::Cancelled;
                }
            }
            self.failed.remove(id);
        }
    }
}

pub(super) struct Reservation<'a> {
    owner: &'a Session,
    ids: Vec<String>,
    receipt: Option<String>,
    irreversible: bool,
}

impl StageTransfer {
    pub(super) fn reserve(
        &self,
        ids: Vec<String>,
        receipt: Option<&String>,
    ) -> PyResult<Reservation<'_>> {
        let mut s = self.owner.state.lock().unwrap();
        if s.closed {
            return Err(failed("native stage session is closed"));
        }
        let mut seen = HashSet::new();
        let receipt = receipt.cloned();
        for id in &ids {
            if !seen.insert(id) || s.stage.active.contains_key(id) {
                return Err(invalid("duplicate diffusion stage request"));
            }
            // A delayed replay may fail after a new publication for the
            // same external ID. Fence that receipt, never its successor.
            if s.stage
                .failed
                .get(id)
                .is_some_and(|set| set.contains(&None) || set.contains(&receipt))
            {
                return Err(failed(
                    "stage payload already claimed or terminally invalid",
                ));
            }
        }
        for id in &ids {
            s.stage.active.insert(id.clone(), Phase::Active);
        }
        Ok(Reservation {
            owner: &self.owner,
            ids,
            receipt,
            irreversible: false,
        })
    }
}

impl Reservation<'_> {
    pub(super) fn check(&self) -> PyResult<()> {
        let state = self.owner.state.lock().unwrap();
        if state.closed
            || self
                .ids
                .iter()
                .any(|id| state.stage.active.get(id) != Some(&Phase::Active))
        {
            return Err(failed("stage transfer cancelled or session closed"));
        }
        Ok(())
    }

    /// Final acceptance becomes irrevocable locally before the first
    /// control send. Later cancellation cannot veto a peer's commit.
    /// Failure anywhere in the collective still prevents all mutations.
    pub(super) fn begin_vote(&self) -> PyResult<()> {
        let mut s = self.owner.state.lock().unwrap();
        if s.closed
            || self
                .ids
                .iter()
                .any(|id| s.stage.active.get(id) != Some(&Phase::Active))
        {
            return Err(failed("stage transfer cancelled before final vote"));
        }
        for id in &self.ids {
            *s.stage.active.get_mut(id).unwrap() = Phase::Voting;
        }
        Ok(())
    }

    pub(super) fn arm(&mut self) {
        self.irreversible = true;
    }
    pub(super) fn commit(&mut self) {
        self.irreversible = false;
    }
}

impl Drop for Reservation<'_> {
    fn drop(&mut self) {
        let mut s = self.owner.state.lock().unwrap();
        for id in self.ids.drain(..) {
            if matches!(
                s.stage.active.remove(&id),
                Some(Phase::Active | Phase::Voting)
            ) && self.irreversible
                && !s.closed
            {
                s.stage
                    .failed
                    .entry(id)
                    .or_default()
                    .insert(self.receipt.clone());
            }
        }
        self.owner.changed.notify_all();
    }
}
