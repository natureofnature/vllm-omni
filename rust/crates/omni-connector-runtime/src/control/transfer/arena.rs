// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::collections::BTreeMap;
use std::io;
use std::sync::{Arc, Mutex};

pub const PAGE: usize = 4096;
pub const GUARD: usize = 32;

#[derive(Debug, Default, Clone, Copy)]
pub struct Occupancy {
    pub buffers: usize,
    pub reserved: usize,
    pub payload: usize,
}

#[derive(Debug)]
struct Available {
    extents: BTreeMap<usize, usize>,
    usage: Occupancy,
}

#[derive(Debug)]
pub struct Arena {
    first_byte: usize,
    bytes: usize,
    slots: usize,
    free: Mutex<Available>,
}

/// Payload starts at a page boundary, with space for guards on both
/// sides. Neither guard nor page padding is included in an SDK write.
#[derive(Debug)]
pub struct Lease {
    owner: Arc<Arena>,
    first: usize,
    span: usize,
    len: usize,
}

impl Arena {
    pub fn new(bytes: usize, slots: usize) -> io::Result<Arc<Self>> {
        Self::at(0, bytes, slots)
    }

    pub(super) fn at(first_byte: usize, bytes: usize, slots: usize) -> io::Result<Arc<Self>> {
        if bytes < 2 * PAGE
            || !bytes.is_multiple_of(PAGE)
            || !first_byte.is_multiple_of(PAGE)
            || first_byte
                .checked_add(bytes)
                .is_none_or(|n| n > isize::MAX as usize - PAGE)
            || slots == 0
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid registered pool limits",
            ));
        }
        Ok(Arc::new(Self {
            first_byte,
            bytes,
            slots,
            free: Mutex::new(Available {
                extents: BTreeMap::from([(0, bytes)]),
                usage: Occupancy::default(),
            }),
        }))
    }

    pub fn capacity(&self) -> usize {
        self.bytes
    }

    /// Ignore temporary allocations. Report whether any amount of
    /// ordinary progress can make a contiguous request fit.
    pub(super) fn headroom<'a>(&self, retained: impl Iterator<Item = &'a Lease>) -> usize {
        let mut spans: Vec<_> = retained
            .filter(|l| std::ptr::eq(l.owner.as_ref(), self))
            .map(|lease| (lease.first, lease.span))
            .collect();
        if spans.len() >= self.slots {
            return 0;
        }
        spans.sort_unstable();
        let mut largest = 0;
        let mut cursor = 0;
        for (first, span) in spans {
            largest = largest.max(first.saturating_sub(cursor));
            cursor = first + span;
        }
        largest
            .max(self.bytes - cursor)
            .saturating_sub(PAGE + GUARD)
    }

    pub fn usage(&self) -> Occupancy {
        self.free.lock().unwrap_or_else(|e| e.into_inner()).usage
    }

    pub fn allocate(self: &Arc<Self>, len: usize) -> io::Result<Arc<Lease>> {
        if len == 0 || len > self.bytes - PAGE - GUARD {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "payload outside registered pool capacity",
            ));
        }
        let span = PAGE + (len + GUARD).next_multiple_of(PAGE);
        let mut free = self
            .free
            .lock()
            .map_err(|_| io::Error::other("pool poisoned"))?;
        let busy = || io::Error::new(io::ErrorKind::WouldBlock, "registered pool in use");
        if free.usage.buffers >= self.slots {
            return Err(busy());
        }
        let (&first, &size) = free
            .extents
            .iter()
            .find(|(_, size)| **size >= span)
            .ok_or_else(busy)?;
        free.extents.remove(&first);
        if size > span {
            free.extents.insert(first + span, size - span);
        }
        free.usage.buffers += 1;
        free.usage.reserved += span;
        free.usage.payload += len;
        Ok(Arc::new(Lease {
            owner: self.clone(),
            first,
            span,
            len,
        }))
    }
}

impl Lease {
    pub(super) fn belongs(&self, arena: &Arc<Arena>) -> bool {
        Arc::ptr_eq(&self.owner, arena)
    }
    pub fn offset(&self) -> usize {
        self.owner.first_byte + self.first + PAGE
    }
    pub fn size(&self) -> usize {
        self.len
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut free = self.owner.free.lock().unwrap_or_else(|e| e.into_inner());
        let mut start = self.first;
        let mut end = self.first + self.span;
        if let Some((&left, &size)) = free.extents.range(..start).next_back() {
            if left + size == start {
                free.extents.remove(&left);
                start = left;
            }
        }
        if let Some(size) = free.extents.remove(&end) {
            end += size;
        }
        free.extents.insert(start, end - start);
        free.usage.buffers -= 1;
        free.usage.reserved -= self.span;
        free.usage.payload -= self.len;
    }
}
