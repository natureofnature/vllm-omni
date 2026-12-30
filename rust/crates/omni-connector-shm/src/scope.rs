// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Deployment lifetime, stage visibility and best-effort FIFO hints.

use super::{hex_digest, uid, ROOT};
use std::ffi::CString;
use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{DirBuilderExt, FileTypeExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

fn private_dir(path: &Path) -> io::Result<File> {
    if let Err(error) = DirBuilder::new().mode(0o700).create(path) {
        if error.kind() != io::ErrorKind::AlreadyExists {
            return Err(error);
        }
    }
    open_private(path)
}

fn open_private(path: &Path) -> io::Result<File> {
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW)
        .open(path)?;
    let info = file.metadata()?;
    if info.uid() != uid() || info.mode() & 0o077 != 0 {
        return Err(io::ErrorKind::PermissionDenied.into());
    }
    Ok(file)
}

/// A sweep or the last peer can remove an empty directory even with
/// our directory descriptor open. Retry only before publishing an entry.
fn publish_entry(directory: &Path, mut create: impl FnMut() -> io::Result<()>) -> io::Result<()> {
    let mut retries = 7;
    loop {
        match private_dir(directory).and_then(|_directory| create()) {
            Err(e) if retries != 0 && e.kind() == io::ErrorKind::NotFound => retries -= 1,
            result => return result,
        }
    }
}

pub struct ChunkScope {
    path: PathBuf,
    file: File,
    posix_prefix: Option<String>,
}

impl ChunkScope {
    pub fn join(path: PathBuf, posix_prefix: Option<String>) -> io::Result<Self> {
        Self::sweep_abandoned();
        loop {
            let file = match private_dir(&path) {
                Err(e) if e.kind() == io::ErrorKind::NotFound && Path::new(ROOT).is_dir() => {
                    continue
                }
                other => other?,
            };
            file.lock_shared()?;
            // Closing the last peer may have retired the directory while
            // this process waited for the shared lock.
            if file.metadata()?.nlink() != 0 {
                let guard = Self {
                    path,
                    file,
                    posix_prefix,
                };
                return Ok(guard);
            }
        }
    }

    // Sweep both guarded formats, including a dead prior launch with
    // the same digest, before taking our own shared lease.
    fn sweep_abandoned() {
        let prefix = format!("omni_shm_visible_{}_", uid());
        let Ok(entries) = fs::read_dir(ROOT) else {
            return;
        };
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(rest) = name.to_str().and_then(|s| s.strip_prefix(&prefix)) else {
                continue;
            };
            if hex_digest(rest, 24) {
                Marker::sweep(
                    &entry.path(),
                    &Path::new(ROOT).join(format!("omni_shm_wake_{}_{rest}", uid())),
                );
                continue;
            }
            let (hash, posix_prefix) = if let Some(hash) = rest.strip_suffix("_posix_v1") {
                (hash, Some(format!("omni_shm_v1_{}_{hash}_", uid())))
            } else if let Some(hash) = rest.strip_suffix("_locked_chunks") {
                (hash, None)
            } else {
                continue;
            };
            if hex_digest(hash, 24) {
                if let Ok(file) = open_private(&entry.path()) {
                    drop(Self {
                        file,
                        path: entry.path(),
                        posix_prefix,
                    });
                }
            }
        }
    }

    fn owns_entry(&self, name: &str) -> bool {
        let Some(prefix) = &self.posix_prefix else {
            return hex_digest(name, 64);
        };
        let segment = name
            .strip_prefix("shm_")
            .and_then(|s| s.strip_suffix("_lockfile.lock"))
            .unwrap_or(name);
        segment
            .strip_prefix(prefix)
            .is_some_and(|key| hex_digest(key, 64))
    }
}

impl Drop for ChunkScope {
    fn drop(&mut self) {
        // On Linux upgrading flock releases our shared lock. A live peer
        // prevents an exclusive retirement, including a concurrent joiner.
        if self.file.try_lock().is_err() || !self.file.metadata().is_ok_and(|i| i.nlink() != 0) {
            return;
        }
        let root = if self.posix_prefix.is_some() {
            Path::new(ROOT)
        } else {
            &self.path
        };
        let Ok(entries) = fs::read_dir(root) else {
            return;
        };
        for entry in entries {
            let Ok(entry) = entry else { return };
            if entry
                .file_name()
                .to_str()
                .is_some_and(|s| self.owns_entry(s))
                && entry
                    .metadata()
                    .is_ok_and(|m| m.uid() == uid() && m.is_file())
                && fs::remove_file(entry.path()).is_err()
            {
                return;
            }
        }
        let _ = fs::remove_dir(&self.path);
    }
}

pub struct Marker {
    path: PathBuf,
    wake: PathBuf,
    tag: &'static str,
    _lease: File,
}

impl Marker {
    pub fn create(
        directory: &Path,
        wake: PathBuf,
        stage: u32,
        tag: &'static str,
        id: &str,
    ) -> io::Result<Self> {
        let path = directory.join(format!("{stage}_{}_{id}", std::process::id()));
        let mut file = OpenOptions::new()
            .write(true)
            .custom_flags(libc::O_TMPFILE)
            .mode(0o600)
            .open(ROOT)?;
        file.lock()?;
        file.write_all(tag.as_bytes())?;
        publish_entry(directory, || super::transfer::link_anonymous(&file, &path))?;
        Ok(Self {
            path,
            wake,
            tag,
            _lease: file,
        })
    }

    pub(super) fn hide(&self) {
        let _ = fs::remove_file(&self.path);
    }

    pub fn visible(&self, stage: u32) -> io::Result<bool> {
        Self::scan(
            self.path.parent().unwrap(),
            &self.wake,
            Some((stage, self.tag)),
        )
    }

    fn sweep(directory: &Path, wake: &Path) {
        // A killed peer can leave an endpoint even while other modes use
        // this deployment. Only the marker lock authorizes its removal.
        if open_private(directory).is_err() {
            return;
        }
        if let Err(err) = open_private(wake) {
            if err.kind() != io::ErrorKind::NotFound {
                return;
            }
        }
        let _ = Self::scan(directory, wake, None);
        let _ = fs::remove_dir(wake);
        let _ = fs::remove_dir(directory);
    }

    fn scan(directory: &Path, wake: &Path, target: Option<(u32, &str)>) -> io::Result<bool> {
        let mut compatible = false;
        let mut mismatch = false;
        for entry in fs::read_dir(directory)? {
            let entry = entry?;
            let name = entry.file_name();
            let Some(name) = name.to_str() else { continue };
            let mut parts = name.split('_');
            let (Some(peer), Some(pid), Some(id), None) =
                (parts.next(), parts.next(), parts.next(), parts.next())
            else {
                continue;
            };
            let Ok(peer) = peer.parse::<u32>() else {
                continue;
            };
            if target.is_some_and(|(wanted, _)| peer != wanted)
                || pid.parse::<u32>().is_err()
                || !hex_digest(id, 32)
            {
                continue;
            }
            let file = match OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
                .open(entry.path())
            {
                Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                other => other?,
            };
            let info = file.metadata()?;
            if !info.is_file() || info.uid() != uid() {
                continue;
            }
            let mut tag = String::new();
            (&file).take(16).read_to_string(&mut tag)?;
            // Legacy Python peers advertise an empty, unlocked file. Only
            // endpoints explicitly opened without a deployment scope may
            // accept it. Scoped endpoints still require a live mode lease.
            if target.is_some_and(|(_, wanted)| wanted.is_empty()) && tag.is_empty() {
                compatible = true;
                continue;
            }
            match file.try_lock() {
                Ok(()) => {
                    if !matches!(tag.as_str(), "locked-v2" | "atomic-v1") {
                        continue;
                    }
                    // The marker also identifies the FIFO. Remove it last
                    // so an interrupted sweep can finish at the next startup.
                    let fifo = wake.join(format!("{peer}_{id}"));
                    if fs::symlink_metadata(&fifo)
                        .is_ok_and(|i| i.uid() == uid() && i.file_type().is_fifo())
                    {
                        fs::remove_file(fifo)?;
                    }
                    let _ = fs::remove_file(entry.path());
                    continue;
                }
                Err(fs::TryLockError::WouldBlock) => {}
                Err(fs::TryLockError::Error(e)) => return Err(e),
            }
            let Some((_, wanted)) = target else { continue };
            if tag == wanted {
                compatible = true;
            } else if !tag.is_empty() {
                mismatch = true;
            }
        }
        if !compatible && !mismatch {
            return Err(io::ErrorKind::WouldBlock.into());
        }
        Ok(compatible)
    }
}

impl Drop for Marker {
    fn drop(&mut self) {
        self.hide();
        // Peers that already published a marker or FIFO prevent rmdir.
        let _ = fs::remove_dir(self.path.parent().unwrap());
        let _ = fs::remove_dir(&self.wake);
    }
}

pub struct Receiver {
    path: PathBuf,
    fifo: File,
    generation: AtomicU64,
}

impl Receiver {
    pub fn open(dir: &Path, stage: u32, id: &str) -> io::Result<Self> {
        let path = dir.join(format!("{stage}_{id}"));
        let name = CString::new(path.as_os_str().as_encoded_bytes()).unwrap();
        publish_entry(dir, || Self::make_fifo(&name))?;
        Self::attach(path)
    }

    fn make_fifo(name: &std::ffi::CStr) -> io::Result<()> {
        // SAFETY: name points to the generated NUL-terminated private path.
        if unsafe { libc::mkfifo(name.as_ptr(), 0o600) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    fn attach(path: PathBuf) -> io::Result<Self> {
        let created = fs::symlink_metadata(&path)?;
        if created.uid() != uid() || !created.file_type().is_fifo() {
            return Err(io::ErrorKind::InvalidData.into());
        }
        // Linux O_RDWR holds a writer open to prevent spurious EOF.
        let fifo = OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(&path)
            .and_then(|file| {
                let opened = file.metadata()?;
                if (opened.dev(), opened.ino()) != (created.dev(), created.ino()) {
                    return Err(io::ErrorKind::InvalidData.into());
                }
                Ok(file)
            })
            .inspect_err(|_| {
                unlink_fifo(&path, &created);
            })?;
        Ok(Self {
            path,
            fifo,
            generation: AtomicU64::new(0),
        })
    }

    pub fn interrupt(&self) {
        self.generation.fetch_add(1, Ordering::Release);
        let _ = (&self.fifo).write_all(&[0]);
    }

    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    pub fn wait(&self, observed: u64, timeout: Duration) -> bool {
        if self.generation() != observed {
            return true;
        }
        let mut fd = libc::pollfd {
            fd: self.fifo.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        let wait = libc::timespec {
            tv_sec: timeout.as_secs().min(i64::MAX as u64) as _,
            tv_nsec: timeout.subsec_nanos() as _,
        };
        // SAFETY: the descriptor is owned by self throughout ppoll. Both
        // arguments refer to live stack variables. No signal mask is supplied.
        let ready = unsafe { libc::ppoll(&mut fd, 1, &wait, std::ptr::null()) };
        if ready > 0 && (&self.fifo).read(&mut [0; 4096]).is_ok_and(|n| n > 0) {
            self.generation.fetch_add(1, Ordering::Release);
        }
        self.generation() != observed
    }
}

fn unlink_fifo(path: &Path, owner: &fs::Metadata) {
    if fs::symlink_metadata(path)
        .is_ok_and(|live| (live.dev(), live.ino()) == (owner.dev(), owner.ino()))
    {
        let _ = fs::remove_file(path);
    }
}

impl Receiver {
    pub(super) fn hide(&self) {
        if let Ok(owner) = self.fifo.metadata() {
            unlink_fifo(&self.path, &owner);
        }
    }
}

impl Drop for Receiver {
    fn drop(&mut self) {
        self.hide();
    }
}

pub fn wake(dir: &Path, stage: u32) {
    let prefix = format!("{stage}_");
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        if !entry
            .file_name()
            .as_encoded_bytes()
            .starts_with(prefix.as_bytes())
        {
            continue;
        }
        if let Ok(mut file) = OpenOptions::new()
            .write(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(entry.path())
        {
            if file.metadata().is_ok_and(|info| info.file_type().is_fifo()) {
                let _ = file.write_all(&[0]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn directory() -> PathBuf {
        let mut nonce = [0; 16];
        File::open("/dev/urandom")
            .unwrap()
            .read_exact(&mut nonce)
            .unwrap();
        Path::new(ROOT).join(format!("omni-test-{:032x}", u128::from_ne_bytes(nonce)))
    }

    #[test]
    fn retiring_empty_wake_directory_retries_only_before_publication() -> io::Result<()> {
        let directory = directory();
        let dir = directory.with_extension("wake");
        let id = "a".repeat(32);
        let marker = Marker::create(&directory, dir.clone(), 2, "atomic-v1", &id)?;
        let path = dir.join(format!("2_{id}"));
        let name = CString::new(path.as_os_str().as_encoded_bytes()).unwrap();
        let mut count = 0;
        publish_entry(&dir, || {
            count += 1;
            match count {
                1..=3 => Marker::sweep(&directory, &dir),
                4..=6 => drop(Marker::create(
                    &directory,
                    dir.clone(),
                    1,
                    "atomic-v1",
                    &"b".repeat(32),
                )?),
                7 => {
                    fs::remove_dir(&dir)?;
                    return open_private(&dir).map(drop);
                }
                _ => (),
            }
            Receiver::make_fifo(&name)
        })?;
        assert_eq!(count, 8);
        // A sender with no reader yet cannot remove a published FIFO.
        wake(&dir, 2);
        Marker::sweep(&directory, &dir);
        assert!(
            matches!(Receiver::open(&dir,2,&id), Err(e) if e.kind()==io::ErrorKind::AlreadyExists)
        );
        let receiver = Receiver::attach(path.clone())?;
        Marker::sweep(&directory, &dir);
        wake(&dir, 2);
        assert!(receiver.wait(0, Duration::from_millis(100)));
        fs::remove_file(&path)?;
        fs::write(&path, b"replacement")?;
        drop(receiver);
        assert_eq!(fs::read(&path)?, b"replacement");
        fs::remove_file(&path)?;
        drop(marker);
        Ok(())
    }

    #[test]
    fn missing_directory_is_bounded_and_other_errors_do_not_retry() -> io::Result<()> {
        let dir = directory();
        let mut attempts = 0;
        let result = publish_entry(&dir, || {
            attempts += 1;
            fs::remove_dir(&dir)?;
            open_private(&dir).map(drop)
        });
        assert_eq!(result.unwrap_err().kind(), io::ErrorKind::NotFound);
        assert_eq!(attempts, 8);
        let result = publish_entry(&dir, || {
            attempts += 1;
            Err(io::ErrorKind::PermissionDenied.into())
        });
        assert_eq!(result.unwrap_err().kind(), io::ErrorKind::PermissionDenied);
        assert_eq!(attempts, 9);
        fs::remove_dir(dir)
    }
}
