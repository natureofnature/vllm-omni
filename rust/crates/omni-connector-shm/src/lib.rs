// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Linux shared-memory operations compatible with the scoped Python connector.

mod scope;
pub mod transfer;

use indexmap::IndexMap;
use scope::{ChunkScope, Marker, Receiver};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{self, Read};
use std::os::unix::fs::MetadataExt;
use std::path::PathBuf;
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

type PublicationRecord = (u64, Option<(String, u64)>);

#[derive(Default)]
struct Pending {
    keys: IndexMap<String, PublicationRecord>,
    cursor: usize,
}

/// Physical resources for one connector. A single instance may be shared by
/// both progress loops. Logical request ordering belongs to the runtime.
pub struct ShmBackend {
    prefix: String,
    wake_directory: Option<PathBuf>,
    receiver: Option<Receiver>,
    marker: Marker,
    pending: Mutex<Pending>,
    _scope: ChunkScope,
}

impl ShmBackend {
    pub fn new(scope: &str, stage: u32, atomic: bool, wakeups: bool) -> io::Result<Self> {
        if scope.is_empty() {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let suffix = format!("{}_{}", uid(), &digest(scope)[..24]);
        let visibility = format!("omni_shm_visible_{suffix}");
        let chunks = format!("{visibility}_locked_chunks");
        let root = PathBuf::from(ROOT);
        let prefix = if atomic {
            format!("{chunks}/")
        } else {
            format!("omni_shm_v1_{suffix}_")
        };
        let guard = if atomic {
            ChunkScope::join(root.join(&chunks), None)?
        } else {
            ChunkScope::join(
                root.join(format!("{visibility}_posix_v1")),
                Some(prefix.clone()),
            )?
        };
        let mut nonce = [0; 16];
        File::open("/dev/urandom")?.read_exact(&mut nonce)?;
        let id = format!("{:032x}", u128::from_ne_bytes(nonce));
        let wake_path = root.join(format!("omni_shm_wake_{suffix}"));
        let wake_directory = wakeups.then(|| wake_path.clone());
        // The marker is the lifetime record for its optional FIFO. A
        // killed process must never leave a FIFO without that record.
        let marker = Marker::create(&root.join(visibility), wake_path, stage, atomic, &id)?;
        let receiver = wake_directory
            .as_ref()
            .and_then(|dir| Receiver::open(dir, stage, &id).ok());
        Ok(Self {
            prefix,
            marker,
            wake_directory,
            receiver,
            pending: Mutex::default(),
            _scope: guard,
        })
    }

    pub fn name(&self, key: &str) -> String {
        format!("{}{}", self.prefix, digest(key))
    }

    pub fn peer_visible(&self, stage: u32) -> bool {
        self.marker.visible(stage).unwrap_or(false)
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
        transfer::check_deadline(end)?;
        if !self.marker.visible(stage)? {
            return Err(Error::Permanent(io::Error::new(
                io::ErrorKind::NotConnected,
                "missing or incompatible SHM peer",
            )));
        }
        self.reap_consumed(4);
        let mut pending = self.pending.lock().unwrap();
        let ino = transfer::publish(&self.name(key), bytes, end)?;
        committed();
        pending.keys.insert(
            key.to_owned(),
            (
                ino,
                owner.map(|(stream, generation)| (stream.to_owned(), generation)),
            ),
        );
        drop(pending);
        if let Some(dir) = &self.wake_directory {
            scope::wake(dir, stage);
        }
        Ok(())
    }

    pub fn claim(&self, key: &str, size: Option<usize>, end: Deadline) -> Result<Vec<u8>, Error> {
        transfer::claim(&self.name(key), size, end)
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

    pub fn cleanup(&self, key: &str) -> io::Result<bool> {
        let mut pending = self.pending.lock().unwrap();
        let Some(&(ino, _)) = pending.keys.get(key) else {
            return Ok(false);
        };
        let removed = transfer::cleanup(&self.name(key), ino)?;
        pending.keys.swap_remove(key);
        Ok(removed)
    }

    pub fn cleanup_prefix(&self, prefix: &str) -> io::Result<usize> {
        self.cleanup_matching(|key, _| {
            key.strip_prefix(prefix)
                .is_some_and(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
        })
    }

    pub fn cleanup_generation(&self, stream: &str, generation: u64) -> io::Result<usize> {
        self.cleanup_matching(|_, owner| {
            owner.is_some_and(|(s, g)| s == stream && *g == generation)
        })
    }

    fn cleanup_matching(
        &self,
        matches: impl Fn(&str, Option<&(String, u64)>) -> bool,
    ) -> io::Result<usize> {
        let mut pending = self.pending.lock().unwrap();
        let mut cleared = 0;
        let mut failure = None;
        let mut index = 0;
        while let Some((key, (ino, owner))) = pending.keys.get_index(index) {
            let ino = *ino;
            if matches(key, owner.as_ref()) {
                match transfer::cleanup(&self.name(key), ino) {
                    Ok(removed) => {
                        cleared += usize::from(removed);
                        pending.keys.swap_remove_index(index);
                    }
                    Err(error) => {
                        failure.get_or_insert(error);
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
            let (key, &(ino, _)) = pending.keys.get_index(index).unwrap();
            let path = PathBuf::from(ROOT).join(self.name(key));
            let consumed = match fs::symlink_metadata(path) {
                Ok(info) => info.ino() != ino,
                Err(e) => e.kind() == io::ErrorKind::NotFound,
            };
            if consumed {
                pending.keys.swap_remove_index(index);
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
        for (key, &(ino, _)) in &pending.keys {
            // A busy claim may still expire. Exclusive scope retirement
            // reclaims anything left after the last peer exits.
            let _ = transfer::cleanup(&self.name(key), ino);
        }
    }
}
