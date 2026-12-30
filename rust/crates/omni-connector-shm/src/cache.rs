// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! A KV sender may retire while the reader holds a provisional SHM claim.
//! Keep the exact publication in Pending. A busy reader can still abandon the
//! claim. Only directly requested busy records share a short retry window.
//! An idle sender retains an abandoned segment until the next KV publish,
//! release (including empty or unknown IDs), close or drain. No reaper thread.

use super::{transfer, Error, Pending, Publication, ShmBackend};
use std::collections::HashSet;
use std::io;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

const ROTATE: usize = 8;
const RETRY: Duration = Duration::from_millis(4);

/// Private receipt across the native KV boundary. Never on the wire.
#[derive(Clone)]
pub struct CacheTicket {
    key: String,
    pub(super) serial: u64,
    parent: String,
}

#[derive(Clone, Default)]
pub struct CacheStats {
    pub retiring: usize,
    /// Successful unlinks by release or rollback, even on partial error.
    pub direct_removals: u64,
    /// Unrelated unlinks, excluding reader claims and close-time cleanup.
    pub opportunistic: u64,
    pub last_error: Option<String>,
}

impl Pending {
    // Only release/rollback presents receipts. Unrelated activity can revisit
    // already marked keys but must never start retiring a live CFG companion.
    fn cache_work(
        &mut self,
        tickets: &[&CacheTicket],
        requested: Option<&HashSet<&str>>,
        limit: usize,
    ) -> Vec<(String, u64)> {
        let mut work = Vec::new();
        let deferred = self.cache.retiring != 0;
        let direct = |parent: &str| requested.is_some_and(|ids| ids.contains(parent));
        // A repeated parent release no longer has its outbox tickets. Include
        // its previously marked records even if the cursor is elsewhere.
        if deferred && requested.is_some_and(|ids| !ids.is_empty()) {
            for (key, record) in &self.keys {
                if record.retiring.as_deref().is_some_and(direct) {
                    work.push((key.clone(), record.serial.unwrap()));
                }
            }
        }
        // The transition to retiring queues each new ticket exactly once.
        for t in tickets {
            if !direct(&t.parent) {
                continue;
            }
            let Some(record) = self
                .keys
                .get_mut(&t.key)
                .filter(|r| r.serial == Some(t.serial) && r.retiring.is_none())
            else {
                continue;
            };
            record.retiring = Some(t.parent.clone());
            self.cache.retiring += 1;
            work.push((t.key.clone(), t.serial));
        }
        if deferred {
            for _ in 0..limit.min(self.keys.len()) {
                let index = self.cache_cursor % self.keys.len();
                self.cache_cursor = index + 1;
                let (key, record) = self.keys.get_index(index).unwrap();
                if record.retiring.as_deref().is_some_and(|p| !direct(p)) {
                    work.push((key.clone(), record.serial.unwrap()));
                }
            }
        }
        work
    }
}

impl ShmBackend {
    pub fn publish_cache(
        &self,
        stage: Option<u32>,
        key: &str,
        bytes: &[u8],
        parent: &str,
    ) -> Result<CacheTicket, Error> {
        // Failure clearing someone else's retired packet must not turn a new
        // put into a failure. The affected receipt stays marked for retry.
        let _ = self.cleanup_cache(&[], Some(&HashSet::new()), Duration::ZERO, ROTATE);
        let mut ticket = CacheTicket {
            key: key.to_owned(),
            parent: parent.to_owned(),
            serial: 0,
        };
        self.publish_frame(
            Publication {
                stage,
                key,
                bytes,
                end: None,
                owner: None,
            },
            None,
            || {},
            Some(&mut ticket),
        )?;
        Ok(ticket)
    }

    /// A release can name parents whose leases were removed on a previous
    /// attempt. Rollback supplies exact tickets only. Count actual unlinks.
    pub fn retire_cache(
        &self,
        tickets: &[&CacheTicket],
        parents: Option<&[String]>,
    ) -> io::Result<usize> {
        let requested = match parents {
            Some(ids) => ids.iter().map(String::as_str).collect(),
            None => tickets.iter().map(|t| t.parent.as_str()).collect(),
        };
        self.cleanup_cache(tickets, Some(&requested), RETRY, ROTATE)
    }

    fn cleanup_cache(
        &self,
        tickets: &[&CacheTicket],
        requested: Option<&HashSet<&str>>,
        budget: Duration,
        limit: usize,
    ) -> io::Result<usize> {
        let start = Instant::now();
        let mut work = self
            .pending
            .lock()
            .unwrap()
            .cache_work(tickets, requested, limit);
        let mut count = 0;
        let mut failure = None;
        while !work.is_empty() {
            // No lock is held across a retry sleep. Recheck the serial under
            // the same lock as linkat and record, even for an identical inode.
            let mut pending = self.pending.lock().unwrap();
            work.retain(|(key, serial)| {
                let Some((idx, _, record)) = pending.keys.get_full(key) else {
                    return false;
                };
                if record.serial != Some(*serial) {
                    return false;
                }
                let Some(parent) = record.retiring.as_deref() else {
                    return false;
                };
                let direct = requested.is_some_and(|ids| ids.contains(parent));
                #[cfg(test)]
                tests::attempt(key);
                match self.cleanup_record(key, record) {
                    Ok(removed) => {
                        pending.forget(idx);
                        if removed && direct {
                            count += 1;
                            pending.cache.direct_removals += 1;
                        } else if removed && requested.is_some() {
                            pending.cache.opportunistic += 1;
                        }
                    }
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => return direct,
                    Err(e) => {
                        pending.cache.last_error = Some(e.to_string());
                        if direct {
                            failure.get_or_insert(e);
                        }
                    }
                }
                false
            });
            drop(pending);
            let remaining = budget.saturating_sub(start.elapsed());
            if work.is_empty() || remaining.is_zero() {
                break;
            }
            std::thread::sleep(remaining.min(Duration::from_millis(1)));
        }
        failure.map_or(Ok(count), Err)
    }

    pub fn cache_stats(&self) -> CacheStats {
        let pending = self.pending.lock().unwrap();
        let mut stats = pending.cache.clone();
        if self.closed.load(Ordering::Acquire) && !pending.cache_closing {
            // The publisher is fenced but an outstanding operation lease
            // can still be completing. Report all KV records, even uncertain puts.
            stats.retiring = pending.keys.values().filter(|r| r.serial.is_some()).count();
        }
        stats
    }

    /// Immediately stop advertising the endpoint, even if a publisher still
    /// has a lease. Its receiver descriptor may be needed to wake a waiter.
    pub fn fence_cache(&self) {
        self.closed.store(true, Ordering::Release);
        self.interrupt_wait();
        if let Some(marker) = &self.marker {
            marker.hide();
        }
        if let Some(receiver) = &self.receiver {
            receiver.hide();
        }
    }

    /// Called with exclusive ownership after the last put lease. Drop the I/O
    /// side but keep ChunkScope alive until settlement or final object drop.
    pub fn drain_cache_step(&mut self, final_lease: bool) -> bool {
        self.receiver.take();
        self.marker.take();
        let mut pending = self.pending.lock().unwrap();
        if !pending.cache_closing {
            pending.cache_closing = true;
            pending.keys.retain(|key, record| {
                if record.serial.is_none() {
                    // Noncache puts retain the original Drop
                    // contract even when sharing this connector with KV.
                    let _ = transfer::cleanup(&self.name(key), record.ino, self.legacy);
                    return false;
                }
                record.retiring.get_or_insert_with(String::new);
                true
            });
            pending.cache.retiring = pending.keys.len();
        }
        drop(pending);
        // A late final lease attempts every KV record once. Explicit
        // close/drain callers use bounded rounds within their shared budget.
        let limit = if final_lease { usize::MAX } else { ROTATE };
        let _ = self.cleanup_cache(&[], None, Duration::ZERO, limit);
        self.pending.get_mut().unwrap().cache.retiring == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::fs::File;
    use std::os::unix::fs::MetadataExt;
    use std::path::PathBuf;

    thread_local! {
        static ATTEMPTS:RefCell<Vec<String>>=const {RefCell::new(Vec::new())};
    }

    pub(super) fn attempt(key: &str) {
        ATTEMPTS.with_borrow_mut(|keys| keys.push(key.to_owned()));
    }

    fn attempts() -> Vec<String> {
        ATTEMPTS.take()
    }

    fn lock_file(tx: &ShmBackend, key: &str) -> PathBuf {
        let name = tx.name(key);
        PathBuf::from(crate::ROOT).join(if tx.locked {
            format!("shm_{name}_lockfile.lock")
        } else {
            name
        })
    }
    fn held(tx: &ShmBackend, key: &str) -> File {
        let f = File::open(lock_file(tx, key)).unwrap();
        f.try_lock().unwrap();
        f
    }

    fn sender(test: &str, atomic: bool) -> ShmBackend {
        let scope = format!("kv-{test}-{}-{atomic}", std::process::id());
        ShmBackend::open(Some(&scope), None, atomic, false).unwrap()
    }

    fn no_files(sender: &ShmBackend, key: &str) {
        let name = sender.name(key);
        let root = PathBuf::from(crate::ROOT);
        assert!(!root.join(&name).exists());
        if sender.locked {
            assert!(!root.join(format!("shm_{name}_lockfile.lock")).exists());
        }
    }

    #[test]
    fn stale_ticket_cannot_remove_replacement_even_with_same_inode() {
        for atomic in [false, true] {
            let tx = sender("reuse", atomic);
            let first = tx.publish_cache(None, "k", b"value", "owner").unwrap();
            let mut next = first.clone();
            {
                let mut pending = tx.pending.lock().unwrap();
                let inode = pending.keys["k"].ino;
                pending.cache_work(&[&first], Some(&HashSet::from(["owner"])), ROTATE);
                assert_eq!(pending.cache.retiring, 1);
                // Force inode reuse without relying on filesystem allocation.
                pending.cache_serial += 1;
                next.serial = pending.cache_serial;
                pending.record("k", inode, None, Some(next.serial));
                assert_eq!(pending.cache.retiring, 0);
            }
            assert_eq!(tx.retire_cache(&[&first], None).unwrap(), 0);
            assert!(PathBuf::from(crate::ROOT).join(tx.name("k")).exists());
            assert_eq!(tx.retire_cache(&[&next, &next], None).unwrap(), 1);
            assert_eq!(tx.retire_cache(&[&next], None).unwrap(), 0);
            no_files(&tx, "k");
        }
    }

    #[test]
    fn rejected_link_preserves_prior_ticket_and_overflow_is_prelink() {
        for atomic in [false, true] {
            let tx = sender("serial", atomic);
            let receipt = tx.publish_cache(None, "k", b"old", "p").unwrap();
            assert!(tx.publish_cache(None, "k", b"blocked", "p").is_err());
            assert_eq!(tx.retire_cache(&[&receipt], None).unwrap(), 1);
            tx.pending.lock().unwrap().cache_serial = u64::MAX;
            assert!(matches!(
                tx.publish_cache(None, "k", b"new", "p"),
                Err(Error::Permanent(_))
            ));
            no_files(&tx, "k");
        }
    }

    #[test]
    fn rotating_retries_reach_debt_past_live_entries() {
        for atomic in [false, true] {
            let tx = sender("rotate", atomic);
            let mut live = Vec::new();
            for i in 0..ROTATE * 2 {
                live.push(
                    tx.publish_cache(None, &i.to_string(), b"live", "p")
                        .unwrap(),
                );
            }
            let receipt = tx.publish_cache(None, "k", b"late", "q").unwrap();
            tx.pending
                .lock()
                .unwrap()
                .cache_work(&[&receipt], Some(&HashSet::from(["q"])), ROTATE);
            for _ in 0..3 {
                assert_eq!(tx.retire_cache(&[], Some(&[])).unwrap(), 0);
            }
            let stats = tx.cache_stats();
            assert_eq!((stats.retiring, stats.opportunistic), (0, 1));
            no_files(&tx, "k");
            for ticket in live {
                assert_eq!(tx.retire_cache(&[&ticket], None).unwrap(), 1);
                no_files(&tx, &ticket.key);
            }
        }
    }

    #[test]
    fn only_direct_busy_records_repeat_and_parent_retry_ignores_cursor() {
        for atomic in [false, true] {
            let tx = sender("busy", atomic);
            let a = tx.publish_cache(None, "a", b"a", "p").unwrap();
            let lock_a = held(&tx, "a");
            assert_eq!(tx.retire_cache(&[&a], None).unwrap(), 0);
            attempts();
            let b = tx.publish_cache(None, "b", b"b", "q").unwrap();
            assert_eq!(attempts(), ["a"]);
            let lock_b = held(&tx, "b");
            assert_eq!(tx.retire_cache(&[&b], None).unwrap(), 0);
            let calls = attempts();
            assert_eq!(calls[0], "b");
            assert_eq!(calls.iter().filter(|k| *k == "a").count(), 1);
            assert!(calls.iter().filter(|k| *k == "b").count() >= 2);
            // The same direct receipt via an outbox and a rollback must
            // produce just one attempt per pass even if the cursor hits it.
            let requested = HashSet::from(["q"]);
            tx.cleanup_cache(&[&b, &b], Some(&requested), Duration::ZERO, ROTATE)
                .unwrap();
            assert_eq!(attempts(), ["b", "a"]);
            let mut live = Vec::new();
            for n in 0..ROTATE * 2 {
                live.push(
                    tx.publish_cache(None, &format!("live{n}"), b"x", "g")
                        .unwrap(),
                );
            }
            tx.pending.lock().unwrap().cache_cursor = ROTATE;
            drop(lock_b);
            assert_eq!(tx.retire_cache(&[], Some(&["q".to_string()])).unwrap(), 1);
            no_files(&tx, "b");
            drop(lock_a);
            assert_eq!(tx.retire_cache(&[], Some(&["p".to_string()])).unwrap(), 1);
            no_files(&tx, "a");
            for receipt in live {
                assert_eq!(tx.retire_cache(&[&receipt], None).unwrap(), 1);
                no_files(&tx, &receipt.key);
            }
        }
    }

    #[test]
    fn missing_lock_fences_cleanup_and_all_puts_before_and_after_retirement() {
        let tx = sender("same-key", false);
        let key = "key0";
        let old = tx.publish_cache(None, key, b"old", "parent").unwrap();
        let path = PathBuf::from(crate::ROOT).join(tx.name(key));
        let lock = lock_file(&tx, key);
        let reader = held(&tx, key);
        let inode = path.symlink_metadata().unwrap().ino();
        std::fs::remove_file(&lock).unwrap();
        for retired in [false, true] {
            if retired {
                assert!(tx.retire_cache(&[&old], None).is_err());
            }
            let intact = || {
                let pending = tx.pending.lock().unwrap();
                assert_eq!(pending.keys[key].serial, Some(old.serial));
                assert_eq!(pending.cache_serial, old.serial);
                assert!(pending.uncertain.is_empty());
                assert_eq!(pending.cache.retiring, usize::from(retired));
                assert_eq!(path.symlink_metadata().unwrap().ino(), inode);
                assert_eq!(std::fs::read(&path).unwrap(), b"old");
                assert!(!lock.exists());
            };
            assert!(
                matches!(tx.publish_to(None,key,b"generic",None,None,||panic!("committed")),
                             Err(Error::Permanent(e)) if e.kind()==io::ErrorKind::AlreadyExists)
            );
            intact();
            assert!(matches!(tx.publish_cache(None,key,b"kv","parent"),
                             Err(Error::Permanent(e)) if e.kind()==io::ErrorKind::AlreadyExists));
            intact();
            assert_eq!(tx.cleanup(key).unwrap_err().kind(), io::ErrorKind::Other);
            intact();
            for cleanup in [
                ShmBackend::cleanup_prefix,
                ShmBackend::cleanup_available_prefix,
            ] {
                tx.publish_to(None, "key1", b"sibling", None, None, || {})
                    .unwrap();
                assert_eq!(
                    cleanup(&tx, "key").unwrap_err().kind(),
                    io::ErrorKind::Other
                );
                no_files(&tx, "key1");
                intact();
            }
        }
        std::fs::remove_file(&path).unwrap();
        drop(reader);
        assert!(!tx.cleanup(key).unwrap());
        assert!(tx.pending.lock().unwrap().keys.is_empty());
        let next = tx.publish_cache(None, key, b"new", "parent").unwrap();
        assert!(next.serial > old.serial);
        assert_eq!(tx.retire_cache(&[&old], None).unwrap(), 0);
        assert_eq!(tx.claim(key, None, None).unwrap(), b"new");
        assert_eq!(tx.reap_consumed(1), 1);
        no_files(&tx, key);

        // Generic cleanup keeps its previous missing-lock contract.
        tx.publish_to(None, key, b"ordinary", None, None, || {})
            .unwrap();
        std::fs::remove_file(lock).unwrap();
        assert!(!tx.cleanup(key).unwrap());
        assert!(tx.pending.lock().unwrap().keys.is_empty());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn unknown_kv_tracks_the_inode_without_reopening_or_returning_a_ticket() {
        for action in ["manual", "busy", "missing", "replacement"] {
            let mut tx = sender(action, false);
            let key = "key0";
            let old = tx.publish_cache(None, key, b"old", "p").unwrap();
            assert_eq!(tx.claim(key, None, None).unwrap(), b"old");
            let put = |tx: &ShmBackend| tx.publish_cache(None, key, b"value", "p");
            transfer::FAIL_AFTER_LINK.set(true);
            assert!(
                matches!(put(&tx), Err(Error::Unknown(e)) if e.raw_os_error()==Some(libc::EIO))
            );
            assert!(matches!(put(&tx), Err(Error::Unknown(_))));
            assert_eq!(tx.retire_cache(&[&old], None).unwrap(), 0);
            {
                let pending = tx.pending.lock().unwrap();
                assert!(pending.keys[key].serial.unwrap() > old.serial);
                assert!(pending.keys[key].retiring.is_none());
            }
            let path = PathBuf::from(crate::ROOT).join(tx.name(key));
            match action {
                "manual" => {
                    assert!(tx.cleanup(key).unwrap());
                    assert!(matches!(put(&tx), Err(Error::Unknown(_))));
                }
                "busy" => {
                    let reader = held(&tx, key);
                    tx.fence_cache();
                    assert!(!tx.drain_cache_step(false));
                    assert_eq!(tx.cache_stats().retiring, 1);
                    drop(reader);
                    assert!(tx.drain_cache_step(false));
                }
                _ => {
                    let reader = held(&tx, key);
                    std::fs::remove_file(lock_file(&tx, key)).unwrap();
                    assert!(tx.cleanup(key).is_err());
                    tx.fence_cache();
                    assert!(!tx.drain_cache_step(false));
                    let _inode = File::open(&path).unwrap();
                    std::fs::remove_file(&path).unwrap();
                    if action == "replacement" {
                        std::fs::write(&path, b"other").unwrap();
                    }
                    assert!(tx.drain_cache_step(false));
                    if action == "replacement" {
                        assert_eq!(std::fs::read(&path).unwrap(), b"other");
                        std::fs::remove_file(path).unwrap();
                    }
                    drop(reader);
                }
            }
            assert!(tx.pending.lock().unwrap().uncertain.contains(key));
            no_files(&tx, key);
        }
    }

    #[test]
    fn missing_lock_keeps_exact_segment_until_restoration_or_exclusive_drop() {
        for restore in [false, true] {
            let mut tx = sender("missing-lock", false);
            let ticket = tx.publish_cache(None, "key", b"value", "p").unwrap();
            let path = PathBuf::from(crate::ROOT).join(tx.name("key"));
            let lock = lock_file(&tx, "key");
            let backup = lock.with_extension("backup");
            let holder = held(&tx, "key");
            if restore {
                std::fs::rename(&lock, &backup).unwrap();
            } else {
                std::fs::remove_file(&lock).unwrap();
            }
            assert!(tx.retire_cache(&[&ticket], None).is_err());
            assert_eq!(tx.cache_stats().retiring, 1);
            assert!(tx.cache_stats().last_error.is_some());
            tx.fence_cache();
            assert!(!tx.drain_cache_step(false));
            assert_eq!(std::fs::read(&path).unwrap(), b"value");
            assert!(!lock.exists());
            drop(holder);
            if restore {
                std::fs::rename(&backup, &lock).unwrap();
                assert!(tx.drain_cache_step(false));
                assert!(!path.exists());
            }
            drop(tx);
            assert!(!lock.exists() && !path.exists() && !backup.exists());
        }
    }
}
