// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Rank and block layout decisions shared by the KV sender and receiver.
//! No tensor, codec, transport or Python dependencies.

use std::ops::Range;

pub mod lease;

pub type Result<T> = std::result::Result<T, &'static str>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Topology {
    source: usize,
    target: usize,
    rank: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadSlice {
    pub parts: usize,
    pub offset: usize,
}

impl HeadSlice {
    pub fn span(self, heads: usize) -> Result<Range<usize>> {
        if self.parts == 0 || self.offset >= self.parts || !heads.is_multiple_of(self.parts) {
            return Err("KV head count must be divisible by the number of rank slices");
        }
        let size = heads / self.parts;
        Ok(self.offset * size..(self.offset + 1) * size)
    }
}

impl Topology {
    pub fn new(source: usize, target: usize, rank: usize) -> Result<Self> {
        let largest = source.max(target);
        if source.min(target) == 0 || !largest.is_multiple_of(source.min(target)) {
            return Err("KV TP sizes must be positive and divisible");
        }
        if rank >= largest {
            return Err("KV rank outside both parallel groups");
        }
        Ok(Self {
            source,
            target,
            rank,
        })
    }

    pub fn sizes(self) -> (usize, usize, usize) {
        (self.source, self.target, self.rank)
    }

    fn peers(self, local: usize, remote: usize) -> Result<Range<usize>> {
        if self.rank >= local {
            return Err("KV rank outside local parallel group");
        }
        if local >= remote {
            let peer = self.rank / (local / remote);
            Ok(peer..peer + 1)
        } else {
            let width = remote / local;
            Ok(self.rank * width..(self.rank + 1) * width)
        }
    }

    pub fn sources(self) -> Result<Range<usize>> {
        self.peers(self.target, self.source)
    }

    pub fn targets(self) -> Result<Range<usize>> {
        self.peers(self.source, self.target)
    }

    pub fn slice(self, target_rank: usize) -> Result<Option<HeadSlice>> {
        if target_rank >= self.target {
            return Err("rank outside target parallel group");
        }
        if self.target <= self.source {
            return Ok(None);
        }
        let parts = self.target / self.source;
        Ok(Some(HeadSlice {
            parts,
            offset: target_rank % parts,
        }))
    }

    fn key(self, request: &str, from: &str, to: &str, source: usize, target: usize) -> String {
        if self.source == 1 && self.target == 1 {
            format!("omni_{from}_to_{to}_kv_cache_{request}")
        } else {
            format!("{request}_{from}_0_{source}_{target}")
        }
    }

    pub fn send_keys(self, request: &str, from: &str, to: &str) -> Result<Vec<(String, usize)>> {
        let targets = self.targets()?;
        let mut keys = Vec::new();
        keys.try_reserve_exact(targets.len())
            .map_err(|_| "too many KV targets")?;
        for target in targets {
            keys.push((self.key(request, from, to, self.rank, target), target));
        }
        Ok(keys)
    }

    pub fn recv_keys(
        self,
        request: &str,
        from: &str,
        to: &str,
    ) -> Result<Vec<(String, Option<usize>)>> {
        let sources = self.sources()?;
        let mut keys = Vec::new();
        keys.try_reserve_exact(sources.len())
            .map_err(|_| "too many KV sources")?;
        for source in sources {
            let rank = (self.target > 1 || self.source > 1).then_some(source);
            keys.push((self.key(request, from, to, source, self.rank), rank));
        }
        Ok(keys)
    }
}

#[derive(Clone, Copy)]
pub enum Purpose {
    RequestForwarding,
    KvTransfer,
    Orchestrator,
}

/// A sender advertises rank zero. Apply the selected source rank once,
/// including when the sender and receiver have unequal TP group sizes.
pub fn rank_port(base: u16, rank: usize) -> Result<u16> {
    if rank >= 64 {
        return Err("KV rank overlaps the next replica's port range");
    }
    base.checked_add((rank * 16) as u16)
        .filter(|port| *port > 0)
        .ok_or("transfer port outside 1..65535")
}

impl Purpose {
    /// Same edge-specific port convention as the vLLM connector configuration.
    pub fn port(self, base: u32, stage: u32, rank: u32, replica: u32) -> Result<u16> {
        if stage >= 16 {
            return Err("from_stage must be in [0, 16)");
        }
        let offset = match self {
            Self::RequestForwarding => 0,
            Self::KvTransfer => 100,
            Self::Orchestrator => 200,
        };
        let first = u64::from(base) + offset + u64::from(replica) * 1024 + u64::from(stage);
        rank_port(
            u16::try_from(first).map_err(|_| "transfer port outside 1..65535")?,
            rank as usize,
        )
    }
}

pub fn port(base: u32, stage: u32, rank: u32, replica: u32) -> Result<u16> {
    Purpose::KvTransfer.port(base, stage, rank, replica)
}

pub fn sample_id(request: &str, index: usize) -> String {
    format!("{request}-sample{index}")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    Stacked(usize),
    Packed,
}

pub fn layout(shape: &[usize], block_size: usize) -> Option<Layout> {
    match shape {
        // Packed FlashAttention must precede dimension-one K/V selection:
        // a two-head tensor has a 2 there as well.
        [_, _, block, width] if *block == block_size && width.is_multiple_of(2) => {
            Some(Layout::Packed)
        }
        [2, _, _, ..] => Some(Layout::Stacked(0)),
        [_, 2, _, ..] => Some(Layout::Stacked(1)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn every_send_has_one_matching_receive() {
        for (source, target) in [(1, 1), (1, 8), (2, 4), (8, 4), (8, 1), (3, 3), (3, 12)] {
            let mut sent = Vec::new();
            let mut received = Vec::new();
            for rank in 0..source {
                let plan = Topology::new(source, target, rank).unwrap();
                sent.extend(
                    plan.send_keys("r", "1", "2")
                        .unwrap()
                        .into_iter()
                        .map(|p| p.0),
                );
            }
            for rank in 0..target {
                let plan = Topology::new(source, target, rank).unwrap();
                received.extend(
                    plan.recv_keys("r", "1", "2")
                        .unwrap()
                        .into_iter()
                        .map(|p| p.0),
                );
            }
            assert_eq!(sent.len(), source.max(target));
            assert_eq!(sent, received);
        }
    }

    #[test]
    fn direct_and_rank_zero_projection_agree() {
        for (purpose, offset) in [
            (Purpose::RequestForwarding, 0),
            (Purpose::KvTransfer, 100),
            (Purpose::Orchestrator, 200),
        ] {
            let mut seen = std::collections::HashSet::new();
            for replica in 0..3 {
                for stage in 0..16 {
                    let first = purpose.port(30100, stage, 0, replica).unwrap();
                    for rank in 0..64 {
                        let actual = purpose.port(30100, stage, rank, replica).unwrap();
                        assert_eq!(
                            u32::from(actual),
                            30100 + offset + replica * 1024 + stage + rank * 16
                        );
                        assert_eq!(actual, rank_port(first, rank as usize).unwrap());
                        assert!(seen.insert(actual));
                    }
                }
            }
        }
        assert!(Purpose::RequestForwarding.port(0, 0, 0, 0).is_err());
        assert!(rank_port(65520, 1).is_err());
        assert_eq!(rank_port(65519, 1).unwrap(), 65535);
    }

    #[test]
    fn invalid_plans_and_ports_are_rejected() {
        assert!(Topology::new(2, 3, 0).is_err());
        assert!(Topology::new(1, 1, 1).is_err());
        assert!(Topology::new(0, 1, 0).is_err());
        let plan = Topology::new(1, 4, 2).unwrap();
        assert!(plan.targets().is_err());
        let slice = plan.slice(2).unwrap().unwrap();
        assert_eq!(slice.span(12).unwrap(), 6..9);
        assert!(slice.span(3).is_err());
        assert_eq!(port(50000, 2, 1, 3).unwrap(), 53190);
        assert!(port(u32::MAX, 2, 1, 3).is_err());
        assert!(port(1, 16, 1, 3).is_err());
        assert!(port(1, 0, 64, 0).is_err());
    }

    #[test]
    fn packed_layout_has_priority() {
        assert_eq!(layout(&[2, 2, 8, 16], 8), Some(Layout::Packed));
        assert_eq!(layout(&[2, 3, 8, 2, 8], 8), Some(Layout::Stacked(0)));
        assert_eq!(layout(&[3, 2, 8, 2, 8], 8), Some(Layout::Stacked(1)));
        assert_eq!(layout(&[99, 1], 8), None);
    }
}
