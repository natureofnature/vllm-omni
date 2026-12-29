// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Per-read capacity is committed before a GET can acquire a remote lease.
//! All decisions here run under the claim table lock. No SDK calls occur.

use super::super::{Pool, Reservation, Usage};
use super::config::Config;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

type Peer = Option<(String, u16)>;

struct Demand {
    key: String,
    peer: Peer,
    bytes: Option<usize>,
}

#[derive(PartialEq, Eq)]
enum State {
    Active,
    Unanswered,
    Fault,
}

struct Slot {
    peer: Peer,
    state: State,
}

#[derive(Default)]
pub(super) struct Admission {
    waiting: VecDeque<Demand>,
    agents: HashMap<usize, Slot>,
}

impl Admission {
    pub fn counts(&self) -> (usize, usize, usize) {
        let pending = self
            .agents
            .values()
            .filter(|slot| slot.state == State::Unanswered)
            .count();
        let faulty = self
            .agents
            .values()
            .filter(|slot| slot.state == State::Fault)
            .count();
        (self.agents.len(), pending, faulty)
    }

    pub fn queue(&mut self, key: String, peer: Peer, bytes: Option<usize>) {
        self.waiting.push_back(Demand { key, peer, bytes });
    }

    pub fn dequeue(&mut self, key: &str) {
        self.waiting.retain(|d| d.key != key);
    }

    pub fn remove(&mut self, id: usize) {
        self.agents.remove(&id);
    }

    pub fn fault(&mut self, id: usize) {
        if let Some(slot) = self.agents.get_mut(&id) {
            slot.state = State::Fault;
        }
    }

    pub fn unanswered(&mut self, id: usize) {
        if let Some(slot) = self.agents.get_mut(&id) {
            slot.state = State::Unanswered;
        }
    }

    pub fn resume(&mut self, id: usize) {
        if let Some(slot) = self.agents.get_mut(&id) {
            debug_assert!(slot.state == State::Unanswered);
            slot.state = State::Active;
        }
    }

    // Err means no available resource can ever meet this demand while
    // quarantines persist. None denotes temporary contention.
    fn fit(&self, cfg: &Config, usage: Usage, demand: &Demand) -> Result<Option<usize>, ()> {
        let count = cfg.read_agents.min(cfg.max_entries);
        let per_peer = count.saturating_sub(1).max(1);
        let same = || self.agents.values().filter(|slot| slot.peer == demand.peer);
        let max_free = cfg.pool_bytes - usage.unavailable_bytes;
        let bytes = demand
            .bytes
            .unwrap_or_else(|| cfg.max_payload.min(max_free));
        if usage.unavailable_entries >= cfg.max_entries
            || bytes > max_free
            || bytes > cfg.max_payload
            || (demand.bytes.is_none() && bytes == 0)
            || self
                .agents
                .values()
                .filter(|slot| slot.state != State::Active)
                .count()
                >= count
            || same().filter(|slot| slot.state != State::Active).count() >= per_peer
        {
            return Err(());
        }
        if self.agents.len() >= count
            || same().count() >= per_peer
            || usage.entries >= cfg.max_entries
            || bytes > cfg.pool_bytes - usage.bytes
        {
            return Ok(None);
        }
        Ok(Some(bytes))
    }

    pub fn grant(
        &mut self,
        key: &str,
        cfg: &Config,
        pool: &Arc<Pool>,
    ) -> Result<Option<(usize, Reservation)>, ()> {
        let usage = pool.usage();
        let demand = self.waiting.iter().find(|d| d.key == key).ok_or(())?;
        let Some(size) = self.fit(cfg, usage, demand)? else {
            return Ok(None);
        };
        // FIFO among demands which can be satisfied. A large or poisoned
        // predecessor cannot hold up a smaller read from a healthy peer.
        if self
            .waiting
            .iter()
            .take_while(|d| d.key != key)
            .any(|d| matches!(self.fit(cfg, usage, d), Ok(Some(_))))
        {
            return Ok(None);
        }
        let Some(reservation) = pool.try_reserve(size) else {
            return Ok(None);
        };
        let id = (0..cfg.read_agents)
            .find(|id| !self.agents.contains_key(id))
            .ok_or(())?;
        self.agents.insert(
            id,
            Slot {
                peer: demand.peer.clone(),
                state: State::Active,
            },
        );
        Ok(Some((id, reservation)))
    }
}
