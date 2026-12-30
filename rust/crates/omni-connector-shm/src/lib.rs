// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Linux shared-memory operations compatible with the scoped Python connector.

mod cache;
mod scope;
pub use cache::{CacheStats, CacheTicket};
pub mod transfer;

use indexmap::IndexMap;
use scope::{ChunkScope, Marker, Receiver};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::os::unix::fs::MetadataExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::Duration;
use transfer::{Deadline, Error};

const ROOT: &str = "/dev/shm";

fn uid() -> u32 {
    // SAFETY: getuid has no preconditions.
    unsafe { libc::getuid() }
}

fn hex_digest(s: &str, len: usize) -> bool {
    s.len() == len
        && s.bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

fn digest(value: &str) -> String {
    format!("{:x}", Sha256::digest(value.as_bytes()))
}

struct PublicationRecord {
    ino: u64,
    owner: Option<(String, u64)>,
    // A KV publication can outlive the logical cache lease. Never identify
    // it by key or inode alone: both can be reused before a delayed release.
    serial: Option<u64>,
    retiring: Option<String>,
}

#[derive(Default)]
struct Pending {
    keys: IndexMap<String, PublicationRecord>,
    // A missing path may mean the peer already read it. Keep this fence
    // for the entire endpoint lifetime, including after cleanup or reaping.
    uncertain: HashSet<String>,
    cursor: usize,
    cache_serial: u64,
    cache_cursor: usize,
    cache: CacheStats,
    cache_closing: bool,
}

impl Pending {
    fn record(&mut self, key: &str, ino: u64, owner: Option<(&str, u64)>, serial: Option<u64>) {
        let owner = owner.map(|(stream, id)| (stream.to_owned(), id));
        let prior = self.keys.insert(
            key.to_owned(),
            PublicationRecord {
                ino,
                owner,
                serial,
                retiring: None,
            },
        );
        if prior.is_some_and(|r| r.retiring.is_some()) {
            self.cache.retiring -= 1;
        }
    }

    fn forget(&mut self, index: usize) {
        let (_, record) = self.keys.swap_remove_index(index).unwrap();
        if record.retiring.is_some() {
            self.cache.retiring -= 1;
        }
    }
}

/// One write and the generation that owns its cleanup.
pub struct Publication<'a> {
    pub stage: Option<u32>,
    pub key: &'a str,
    pub bytes: &'a [u8],
    pub end: Deadline,
    pub owner: Option<(&'a str, u64)>,
}

/// Physical resources for one connector. A single instance may be shared by
/// both progress loops. Logical request ordering belongs to the runtime.
pub struct ShmBackend {
    prefix: String,
    wake_directory: Option<PathBuf>,
    receiver: Option<Receiver>,
    marker: Option<Marker>,
    legacy: bool,
    locked: bool,
    pending: Mutex<Pending>,
    closed: AtomicBool,
    _scope: Option<ChunkScope>,
}

impl ShmBackend {
    pub fn new(scope: &str, stage: u32, atomic: bool, wakeups: bool) -> io::Result<Self> {
        Self::open(Some(scope), Some(stage), atomic, wakeups)
    }

    /// A generic connector may have no stage identity or no deployment scope.
    /// The runtime constructor above always requires both.
    pub fn open(
        scope: Option<&str>,
        stage: Option<u32>,
        atomic: bool,
        wakeups: bool,
    ) -> io::Result<Self> {
        if scope == Some("") {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let ppid = std::os::unix::process::parent_id();
        let legacy_scope = format!("ppid_{ppid}");
        let suffix = format!(
            "{}_{}",
            uid(),
            &digest(scope.unwrap_or(&legacy_scope))[..24]
        );
        let visibility = format!("omni_shm_visible_{suffix}");
        let chunks = format!("{visibility}_locked_chunks");
        let root = PathBuf::from(ROOT);
        let (prefix, guard) = if atomic {
            (
                format!("{chunks}/"),
                Some(ChunkScope::join(root.join(&chunks), None)?),
            )
        } else if scope.is_some() {
            let prefix = format!("omni_shm_v1_{suffix}_");
            let guard = ChunkScope::join(
                root.join(format!("{visibility}_posix_v1")),
                Some(prefix.clone()),
            )?;
            (prefix, Some(guard))
        } else {
            (String::new(), None)
        };
        let wake_path = if scope.is_some() {
            root.join(format!("omni_shm_wake_{suffix}"))
        } else {
            root.join(format!("omni_shm_wake_{}_{ppid}", uid()))
        };
        let wake_directory = wakeups.then(|| wake_path.clone());
        let (marker, receiver) = if let Some(stage) = stage {
            let mut nonce = [0; 16];
            File::open("/dev/urandom")?.read_exact(&mut nonce)?;
            let id = format!("{:032x}", u128::from_ne_bytes(nonce));
            let tag = match (scope, atomic) {
                (None, _) => "",
                (_, true) => "atomic-v1",
                (_, false) => "locked-v2",
            };
            let marker = Marker::create(&root.join(visibility), wake_path, stage, tag, &id)?;
            let receiver = wake_directory.as_ref().and_then(|dir| {
                Receiver::open(dir, stage, &id)
                    .inspect_err(|error| {
                        let _ = writeln!(
                            io::stderr(),
                            "omni-shm stage {stage} FIFO unavailable ({error}), using timed polling"
                        );
                    })
                    .ok()
            });
            (Some(marker), receiver)
        } else {
            (None, None)
        };
        Ok(Self {
            prefix,
            marker,
            wake_directory,
            receiver,
            legacy: scope.is_none() && !atomic,
            locked: !atomic,
            pending: Mutex::default(),
            closed: AtomicBool::new(false),
            _scope: guard,
        })
    }

    pub fn name(&self, key: &str) -> String {
        if self.legacy {
            key.to_owned()
        } else {
            format!("{}{}", self.prefix, digest(key))
        }
    }

    pub fn checked_name(&self, key: &str) -> io::Result<String> {
        if self.legacy {
            transfer::validate_legacy_key(key)?;
        }
        Ok(self.name(key))
    }

    fn visible(&self, stage: u32) -> io::Result<bool> {
        self.marker
            .as_ref()
            .map_or(Ok(true), |marker| marker.visible(stage))
    }

    pub fn peer_visible(&self, stage: u32) -> bool {
        self.visible(stage).unwrap_or(false)
    }

    pub fn publish(&self, stage: u32, key: &str, bytes: &[u8], end: Deadline) -> Result<(), Error> {
        self.publish_recorded(stage, key, bytes, end, None, || {})
    }

    /// Record publication before pending-key bookkeeping and FIFO hints.
    pub fn publish_recorded(
        &self,
        stage: u32,
        key: &str,
        bytes: &[u8],
        end: Deadline,
        owner: Option<(&str, u64)>,
        committed: impl FnOnce(),
    ) -> Result<(), Error> {
        self.publish_to(Some(stage), key, bytes, end, owner, committed)
    }

    /// A nonnumeric destination is a legacy logical route with no stage FIFO.
    pub fn publish_to(
        &self,
        stage: Option<u32>,
        key: &str,
        bytes: &[u8],
        end: Deadline,
        owner: Option<(&str, u64)>,
        committed: impl FnOnce(),
    ) -> Result<(), Error> {
        self.publish_with_permit(
            Publication {
                stage,
                key,
                bytes,
                end,
                owner,
            },
            None,
            committed,
        )
    }

    pub fn uses_key_lock(&self) -> bool {
        self.locked
    }

    /// The lock file alone carries no payload. A refused permit releases it
    /// without opening a data file or changing a prior publication.
    pub fn publish_with_permit(
        &self,
        frame: Publication<'_>,
        begin: Option<&dyn Fn() -> Result<(), Error>>,
        committed: impl FnOnce(),
    ) -> Result<(), Error> {
        self.publish_frame(frame, begin, committed, None)
    }

    fn publish_frame(
        &self,
        frame: Publication<'_>,
        begin: Option<&dyn Fn() -> Result<(), Error>>,
        committed: impl FnOnce(),
        cache: Option<&mut CacheTicket>,
    ) -> Result<(), Error> {
        let Publication {
            stage,
            key,
            bytes,
            end,
            owner,
        } = frame;
        transfer::check_deadline(end)?;
        self.reap_consumed(4);
        let mut pending = self.pending.lock().unwrap();
        if self.closed.load(Ordering::Acquire) {
            return Err(Error::Permanent(io::Error::other("closed SHM connector")));
        }
        if pending.uncertain.contains(key) {
            // The earlier operation is still ambiguous. A new ordered
            // attempt refused here has definitely not written anything.
            let error = io::Error::other(format!("uncertain SHM key {key:?} cannot be reused"));
            return Err(if begin.is_some() {
                Error::Permanent(error)
            } else {
                Error::Unknown(error)
            });
        }
        if !stage.map_or(Ok(true), |id| self.visible(id))? {
            return Err(Error::Permanent(io::Error::new(
                io::ErrorKind::NotConnected,
                "missing or incompatible SHM peer",
            )));
        }
        // A reader may still hold the unlinked lock file. Even a failed
        // same-key put could create a second lock protecting the live bytes.
        // Fence all puts on this KV record, even before the first retirement.
        if self.locked && pending.keys.get(key).is_some_and(|r| r.serial.is_some()) {
            match fs::symlink_metadata(PathBuf::from(ROOT).join(self.name(key))) {
                Ok(_) => return Err(io::Error::from_raw_os_error(libc::EEXIST).into()),
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => return Err(e.into()),
            }
        }
        // Allocate once, before linkat. Ambiguous publication calls the
        // inode hook and returns Unknown; a definite failure never calls it.
        let serial = if let Some(ticket) = cache {
            pending.cache_serial = pending
                .cache_serial
                .checked_add(1)
                .ok_or_else(|| Error::Permanent(io::Error::other("SHM cache serial exhausted")))?;
            ticket.serial = pending.cache_serial;
            Some(ticket.serial)
        } else {
            None
        };
        let ino =
            transfer::publish_named(&self.name(key), bytes, end, self.legacy, begin, |ino| {
                pending.uncertain.insert(key.to_owned());
                pending.record(key, ino, owner, serial);
            })?;
        committed();
        pending.record(key, ino, owner, serial);
        drop(pending);
        if let (Some(dir), Some(stage)) = (&self.wake_directory, stage) {
            scope::wake(dir, stage);
        }
        Ok(())
    }

    pub fn claim(&self, key: &str, size: Option<usize>, end: Deadline) -> Result<Vec<u8>, Error> {
        self.claim_limited(key, size, end, usize::MAX)
    }

    pub fn claim_limited(
        &self,
        key: &str,
        size: Option<usize>,
        end: Deadline,
        max_bytes: usize,
    ) -> Result<Vec<u8>, Error> {
        self.claim_limited_if(key, size, end, max_bytes, || Some(()))
    }

    /// Invoke a nonblocking grant after locking and validating the exact
    /// file, immediately before destructive unlink. Keep it through read.
    pub fn claim_limited_if<G>(
        &self,
        key: &str,
        size: Option<usize>,
        end: Deadline,
        max_bytes: usize,
        grant: impl FnOnce() -> Option<G>,
    ) -> Result<Vec<u8>, Error> {
        transfer::claim_named(&self.name(key), size, end, self.legacy, max_bytes, grant)
    }

    /// A publisher holds this lock from its final admission check through
    /// link and bookkeeping. No later link is possible after this returns.
    pub fn stop_publications(&self) {
        let _fence = self.pending.lock().unwrap();
        self.closed.store(true, Ordering::Release);
    }

    /// Wake a blocked receive loop when the owner shuts down.
    pub fn interrupt_wait(&self) {
        if let Some(receiver) = &self.receiver {
            receiver.interrupt();
        }
    }

    pub fn get_wakeup_generation(&self) -> Option<u64> {
        self.receiver.as_ref().map(Receiver::generation)
    }

    pub fn wait_for_change(&self, generation: u64, timeout: Duration) -> bool {
        self.receiver
            .as_ref()
            .is_some_and(|r| r.wait(generation, timeout))
    }

    fn cleanup_record(&self, key: &str, record: &PublicationRecord) -> io::Result<bool> {
        let name = self.name(key);
        let removed = transfer::cleanup(&name, record.ino, self.legacy)?;
        // A missing lock also returns false. A reader may still hold its
        // unlinked inode, so retain the exact KV publication for later.
        if !removed && self.locked && record.serial.is_some() {
            match fs::symlink_metadata(PathBuf::from(ROOT).join(name)) {
                Ok(info) if info.ino() == record.ino => {
                    return Err(io::Error::other("KV segment exists without owning lock"));
                }
                Ok(_) => (),
                Err(e) if e.kind() == io::ErrorKind::NotFound => (),
                Err(e) => return Err(io::Error::other(e)),
            }
        }
        Ok(removed)
    }

    pub fn cleanup(&self, key: &str) -> io::Result<bool> {
        let mut pending = self.pending.lock().unwrap();
        let Some((index, _, record)) = pending.keys.get_full(key) else {
            return Ok(false);
        };
        let removed = match self.cleanup_record(key, record) {
            // A claimant still owns the lock. It may yet abandon the
            // receive, so the same inode must remain eligible for cleanup.
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => return Ok(false),
            result => result?,
        };
        pending.forget(index);
        Ok(removed)
    }

    pub fn cleanup_prefix(&self, prefix: &str) -> io::Result<usize> {
        self.cleanup_prefix_with(prefix, false)
    }

    /// Ordinary caller cleanup skips an in-progress claim. The ordered
    /// runtime uses strict cleanup errors to schedule generation retries.
    pub fn cleanup_available_prefix(&self, prefix: &str) -> io::Result<usize> {
        self.cleanup_prefix_with(prefix, true)
    }

    fn cleanup_prefix_with(&self, prefix: &str, skip_busy: bool) -> io::Result<usize> {
        self.cleanup_matching(skip_busy, |key, _| {
            key.strip_prefix(prefix)
                .is_some_and(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
        })
    }

    pub fn cleanup_generation(&self, stream: &str, generation: u64) -> io::Result<usize> {
        self.cleanup_matching(false, |_, owner| {
            owner.is_some_and(|(s, g)| s == stream && *g == generation)
        })
    }

    fn cleanup_matching(
        &self,
        skip_busy: bool,
        matches: impl Fn(&str, Option<&(String, u64)>) -> bool,
    ) -> io::Result<usize> {
        let mut pending = self.pending.lock().unwrap();
        let mut cleared = 0;
        let mut failure = None;
        let mut index = 0;
        while let Some((key, record)) = pending.keys.get_index(index) {
            if matches(key, record.owner.as_ref()) {
                match self.cleanup_record(key, record) {
                    Ok(removed) => {
                        cleared += usize::from(removed);
                        pending.forget(index);
                    }
                    Err(error) => {
                        if !skip_busy || error.kind() != io::ErrorKind::WouldBlock {
                            failure.get_or_insert(error);
                        }
                        index += 1;
                    }
                }
            } else {
                index += 1;
            }
        }
        failure.map_or(Ok(cleared), Err)
    }

    /// Bound the number of filesystem probes regardless of queued payloads.
    pub fn reap_consumed(&self, max_keys: usize) -> usize {
        let mut pending = self.pending.lock().unwrap();
        let total = pending.keys.len();
        for _ in 0..max_keys.min(total) {
            let index = pending.cursor % pending.keys.len();
            let (key, record) = pending.keys.get_index(index).unwrap();
            let path = PathBuf::from(ROOT).join(self.name(key));
            let consumed = match fs::symlink_metadata(path) {
                Ok(info) => info.ino() != record.ino,
                Err(e) => e.kind() == io::ErrorKind::NotFound,
            };
            if consumed {
                pending.forget(index);
                pending.cursor = index;
            } else {
                pending.cursor = index + 1;
            }
        }
        total - pending.keys.len()
    }
}

impl Drop for ShmBackend {
    fn drop(&mut self) {
        let pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        for (key, record) in &pending.keys {
            // A busy claim may still expire. Exclusive scope retirement
            // reclaims anything left after the last peer exits.
            let _ = transfer::cleanup(&self.name(key), record.ino, self.legacy);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::thread;

    #[test]
    fn shutdown_fences_admitted_publishers_through_bookkeeping() {
        let scope = format!("close-fence-{}", std::process::id());
        for atomic in [false, true] {
            let tx = ShmBackend::open(Some(&scope), None, atomic, false).unwrap();
            thread::scope(|threads| {
                let (linked, link_seen) = mpsc::channel();
                let (resume, release) = mpsc::channel();
                let (stopped, closed) = mpsc::channel();
                let sender = &tx;
                threads.spawn(move || {
                    sender
                        .publish_to(None, "r", b"x", None, None, || {
                            linked.send(()).unwrap();
                            release.recv_timeout(Duration::from_secs(3)).unwrap();
                        })
                        .unwrap();
                });
                link_seen.recv_timeout(Duration::from_secs(3)).unwrap();
                threads.spawn(move || {
                    sender.stop_publications();
                    stopped.send(()).unwrap();
                });
                assert!(matches!(
                    closed.recv_timeout(Duration::from_millis(30)),
                    Err(mpsc::RecvTimeoutError::Timeout)
                ));
                resume.send(()).unwrap();
                closed.recv_timeout(Duration::from_secs(3)).unwrap();
                assert!(tx.cleanup("r").unwrap());
                assert!(matches!(
                    tx.publish_to(None, "r", b"late", None, None, || panic!("late commit")),
                    Err(Error::Permanent(_))
                ));
            });
        }
    }
}
