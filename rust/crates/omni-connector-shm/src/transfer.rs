// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Stateless data operations. The caller owns scope lifetime and key authorization.

use super::{hex_digest, uid, ROOT};
use std::ffi::CString;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::time::Duration;

#[derive(Debug)]
pub enum Error {
    Expired,
    Miss,
    Retryable(io::Error),
    Permanent(io::Error),
    Unknown(io::Error),
    Consumed(io::Error),
}

impl From<io::Error> for Error {
    fn from(error: io::Error) -> Self {
        match error.kind() {
            io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted => Self::Retryable(error),
            _ if matches!(
                error.raw_os_error(),
                Some(libc::EMFILE | libc::ENFILE | libc::ENOMEM | libc::ENOSPC)
            ) =>
            {
                Self::Retryable(error)
            }
            _ => Self::Permanent(error),
        }
    }
}

fn before_claim(error: io::Error) -> Error {
    match error.kind() {
        io::ErrorKind::NotFound | io::ErrorKind::WouldBlock => Error::Miss,
        _ => error.into(),
    }
}

pub type Deadline = Option<Duration>;

pub fn monotonic() -> io::Result<Duration> {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: ts is a valid writable timespec for the duration of the call.
    if unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(Duration::new(ts.tv_sec as u64, ts.tv_nsec as u32))
}

pub fn check_deadline(deadline: Deadline) -> Result<(), Error> {
    if let Some(end) = deadline {
        if monotonic()? >= end {
            return Err(Error::Expired);
        }
    }
    Ok(())
}

/// Exact physical name, including the private directory for atomic chunks.
/// Never accept a caller-provided arbitrary path or a foreign UID.
struct Segment<'a> {
    name: &'a str,
    path: PathBuf,
    lock: Option<PathBuf>,
}

impl<'a> Segment<'a> {
    fn for_endpoint(name: &'a str, legacy: bool) -> io::Result<Self> {
        if !legacy {
            return Self::parse(name);
        }
        validate_legacy_key(name)?;
        Ok(Self {
            name,
            path: PathBuf::from(ROOT).join(name),
            lock: Some(PathBuf::from(format!("{ROOT}/shm_{name}_lockfile.lock"))),
        })
    }

    fn parse(name: &'a str) -> io::Result<Self> {
        let invalid = || io::Error::new(io::ErrorKind::InvalidInput, "invalid scoped SHM name");
        let (scope, key, lock) = if let Some((directory, key)) = name.split_once('/') {
            let scope = directory
                .strip_prefix(&format!("omni_shm_visible_{}_", uid()))
                .and_then(|s| s.strip_suffix("_locked_chunks"))
                .ok_or_else(invalid)?;
            (scope, key, None)
        } else {
            let (scope, key) = name
                .strip_prefix(&format!("omni_shm_v1_{}_", uid()))
                .and_then(|s| s.split_once('_'))
                .ok_or_else(invalid)?;
            (
                scope,
                key,
                Some(PathBuf::from(format!("{ROOT}/shm_{name}_lockfile.lock"))),
            )
        };
        if !hex_digest(scope, 24) || !hex_digest(key, 64) {
            return Err(invalid());
        }
        let path = PathBuf::from(ROOT).join(name);
        if lock.is_none() {
            // The owner holds the deployment lock. Reject a redirected or
            // public parent even on the stateless helper path.
            let dir = fs::symlink_metadata(path.parent().unwrap())?;
            if !dir.is_dir() || dir.uid() != uid() || dir.mode() & 0o077 != 0 {
                return Err(io::ErrorKind::PermissionDenied.into());
            }
        }
        Ok(Self { name, path, lock })
    }

    // Nonblocking for both directions. A busy writer returns definite
    // non-publication to the owner, who decides whether to retry.
    fn acquire(&self, create: bool) -> io::Result<Option<File>> {
        let Some(path) = &self.lock else {
            return Ok(None);
        };
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(create)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(path)?;
        file.try_lock().map_err(io::Error::from)?;
        // A previous consumer may have removed this lock while we opened it.
        let info = file.metadata()?;
        if !info.is_file() || info.uid() != uid() {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        if info.nlink() == 0 {
            return Err(io::ErrorKind::WouldBlock.into());
        }
        Ok(Some(file))
    }

    fn remove_lock(&self) {
        if let Some(lock) = &self.lock {
            let _ = fs::remove_file(lock);
        }
    }

    fn open_locked(&self) -> io::Result<File> {
        let name = CString::new(format!("/{}", self.name)).expect("validated SHM name");
        let flags = libc::O_RDONLY;
        // SAFETY: name is NUL-terminated. On success we take sole ownership of fd.
        let fd = unsafe {
            libc::shm_open(
                name.as_ptr(),
                flags | libc::O_CLOEXEC | libc::O_NONBLOCK,
                0o600,
            )
        };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: fd is a newly opened valid descriptor.
        Ok(unsafe { File::from_raw_fd(fd) })
    }

    fn publish_locked(
        &self,
        bytes: &[u8],
        deadline: Deadline,
        begin: Option<&dyn Fn() -> Result<(), Error>>,
        uncertain: impl FnOnce(u64),
    ) -> Result<u64, Error> {
        let guard = self.acquire(true)?.expect("locked SHM path");
        if begin.is_some() {
            let locked = guard.metadata()?;
            let current = fs::symlink_metadata(self.lock.as_ref().expect("locked SHM path"))?;
            if (locked.dev(), locked.ino()) != (current.dev(), current.ino()) {
                return Err(io::Error::from(io::ErrorKind::WouldBlock).into());
            }
        }
        // Keep the POSIX final name invisible until all bytes have
        // been written, even if the writer is killed inside write_all.
        begin
            .map_or(Ok(()), |start| start())
            .and_then(|()| self.publish_atomic(bytes, deadline, uncertain))
            .inspect_err(|_| {
                if matches!(self.path.try_exists(), Ok(false)) {
                    self.remove_lock();
                }
            })
    }

    fn publish_atomic(
        &self,
        bytes: &[u8],
        deadline: Deadline,
        uncertain: impl FnOnce(u64),
    ) -> Result<u64, Error> {
        let mut file = OpenOptions::new()
            .write(true)
            .mode(0o600)
            .custom_flags(libc::O_TMPFILE)
            .open(ROOT)?;
        file.write_all(bytes)?;
        let ino = file.metadata()?.ino();
        check_deadline(deadline)?;
        let linked = link_anonymous(&file, &self.path);
        #[cfg(test)]
        let linked = linked.and_then(|()| {
            if FAIL_AFTER_LINK.replace(false) {
                Err(io::Error::from_raw_os_error(libc::EIO))
            } else {
                Ok(())
            }
        });
        if let Err(error) = linked {
            return match error.raw_os_error() {
                Some(libc::EEXIST) => Err(error.into()),
                Some(libc::ENOSPC | libc::EDQUOT) => Err(Error::Retryable(error)),
                _ => {
                    // The peer may have already consumed the link. Neither a
                    // failed stat nor a missing path proves non-publication.
                    uncertain(ino);
                    Err(Error::Unknown(error))
                }
            };
        }
        Ok(ino)
    }
}

#[cfg(test)]
thread_local! {
    pub(super) static FAIL_AFTER_LINK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Atomically expose a fully initialized payload or endpoint marker.
pub(crate) fn link_anonymous(file: &File, path: &Path) -> io::Result<()> {
    let src = CString::new(format!("/proc/self/fd/{}", file.as_raw_fd())).unwrap();
    let dst = CString::new(path.as_os_str().as_encoded_bytes()).unwrap();
    // SAFETY: both paths are valid C strings. The temporary file remains
    // open through linkat, the unique publication point.
    if unsafe {
        libc::linkat(
            libc::AT_FDCWD,
            src.as_ptr(),
            libc::AT_FDCWD,
            dst.as_ptr(),
            libc::AT_SYMLINK_FOLLOW,
        )
    } != 0
    {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

// Only the explicitly unscoped endpoint can use a legacy POSIX key. The
// stateless batch helpers still require fully scoped physical names.
pub(crate) fn validate_legacy_key(key: &str) -> io::Result<()> {
    if matches!(key, "" | "." | "..")
        || key.contains(['/', '\0'])
        || key.starts_with("omni_shm_")
        || (key.starts_with("shm_") && key.ends_with("_lockfile.lock"))
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid unscoped SHM key",
        ));
    }
    Ok(())
}

/// Returns the published inode for exact cleanup. A successful return commits
/// even if the peer has already claimed the file.
pub fn publish(name: &str, bytes: &[u8], deadline: Deadline) -> Result<u64, Error> {
    publish_named(name, bytes, deadline, false, None, |_| {})
}

pub(crate) fn publish_named(
    name: &str,
    bytes: &[u8],
    deadline: Deadline,
    legacy: bool,
    begin: Option<&dyn Fn() -> Result<(), Error>>,
    uncertain: impl FnOnce(u64),
) -> Result<u64, Error> {
    check_deadline(deadline)?;
    if bytes.is_empty() {
        return Err(io::Error::from(io::ErrorKind::InvalidInput).into());
    }
    let segment = Segment::for_endpoint(name, legacy)?;
    if segment.lock.is_some() {
        segment.publish_locked(bytes, deadline, begin, uncertain)
    } else {
        if let Some(start) = begin {
            start()?;
        }
        segment.publish_atomic(bytes, deadline, uncertain)
    }
}

pub fn claim(name: &str, size: Option<usize>, deadline: Deadline) -> Result<Vec<u8>, Error> {
    claim_named(name, size, deadline, false, usize::MAX, || Some(()))
}

pub(crate) fn claim_named<G>(
    name: &str,
    size: Option<usize>,
    deadline: Deadline,
    legacy: bool,
    max_bytes: usize,
    grant: impl FnOnce() -> Option<G>,
) -> Result<Vec<u8>, Error> {
    check_deadline(deadline)?;
    let segment = Segment::for_endpoint(name, legacy)?;
    let _guard = segment.acquire(false).map_err(before_claim)?;
    let mut file = if segment.lock.is_some() {
        segment.open_locked()
    } else {
        OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(&segment.path)
    }
    .map_err(before_claim)?;
    if segment.lock.is_none() {
        // Claim and cleanup must agree on the same inode before unlinking.
        file.try_lock()
            .map_err(io::Error::from)
            .map_err(before_claim)?;
    }
    let info = file.metadata().map_err(before_claim)?;
    if info.nlink() == 0 {
        return Err(Error::Miss);
    }
    if !info.is_file() || info.uid() != uid() {
        return Err(io::Error::from(io::ErrorKind::PermissionDenied).into());
    }
    check_deadline(deadline)?;
    let _grant = grant().ok_or(Error::Expired)?;
    fs::remove_file(&segment.path).map_err(before_claim)?;
    segment.remove_lock();
    // Destructive claim won. Never convert a later failure to a miss.
    let len = usize::try_from(info.len())
        .map_err(|_| Error::Consumed(io::Error::from(io::ErrorKind::InvalidData)))?;
    if len == 0 || len > max_bytes || size.is_some_and(|expected| expected != len) {
        return Err(Error::Consumed(io::Error::new(
            io::ErrorKind::InvalidData,
            "SHM payload length mismatch",
        )));
    }
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .map_err(|e| Error::Consumed(io::Error::other(e)))?;
    data.resize(len, 0);
    file.read_exact(&mut data).map_err(Error::Consumed)?;
    Ok(data)
}

pub(crate) fn cleanup(name: &str, ino: u64, legacy: bool) -> io::Result<bool> {
    let segment = Segment::for_endpoint(name, legacy)?;
    let _guard = match segment.acquire(false) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
        other => other?,
    };
    let _chunk = if segment.lock.is_none() {
        let file = match OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(&segment.path)
        {
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
            other => other?,
        };
        file.try_lock().map_err(io::Error::from)?;
        let info = file.metadata()?;
        if info.ino() != ino || info.nlink() == 0 {
            return Ok(false);
        }
        Some(file)
    } else {
        None
    };
    match fs::symlink_metadata(&segment.path) {
        Ok(info) if info.ino() == ino => {}
        Ok(_) => return Ok(false),
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(e),
    }
    match fs::remove_file(&segment.path) {
        Ok(()) => {
            segment.remove_lock();
            Ok(true)
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ShmBackend;

    #[test]
    fn ambiguous_link_fences_key_after_claim_cleanup_and_reap() {
        for atomic in [false, true] {
            for scope in [None, Some(format!("unknown-{}", std::process::id()))] {
                let tx = ShmBackend::open(scope.as_deref(), None, atomic, false).unwrap();
                let rx = ShmBackend::open(scope.as_deref(), None, atomic, false).unwrap();
                let put = |key: &str| {
                    tx.publish_to(None, key, b"message", None, None, || {
                        panic!("unknown commit")
                    })
                };
                for action in ["claim", "cleanup", "close"] {
                    let key = format!("uncertain-{}-{action}", std::process::id());
                    FAIL_AFTER_LINK.set(true);
                    assert!(
                        matches!(put(&key), Err(Error::Unknown(e)) if e.raw_os_error() == Some(libc::EIO))
                    );
                    assert!(tx.pending.lock().unwrap().keys[&key].serial.is_none());
                    match action {
                        "claim" => {
                            assert_eq!(rx.claim(&key, None, None).unwrap(), b"message");
                            assert_eq!(tx.reap_consumed(8), 1);
                        }
                        "cleanup" => assert!(tx.cleanup(&key).unwrap()),
                        _ => continue,
                    }
                    assert!(matches!(put(&key), Err(Error::Unknown(_))));
                    assert!(matches!(rx.claim(&key, None, None), Err(Error::Miss)));
                }
                drop(tx);
                let key = format!("uncertain-{}-close", std::process::id());
                assert!(matches!(rx.claim(&key, None, None), Err(Error::Miss)));
            }
        }
    }

    #[test]
    fn expiry_after_lock_creation_removes_only_an_unoccupied_lock() {
        let name = format!(
            "omni_shm_v1_{}_{:024x}_{:064x}",
            uid(),
            std::process::id(),
            1
        );
        let segment = Segment::parse(&name).unwrap();
        let lock = segment.lock.as_ref().unwrap();
        assert!(matches!(
            segment.publish_locked(b"x", Some(Duration::ZERO), None, |_| {}),
            Err(Error::Expired)
        ));
        assert!(!lock.exists());
        let ino = segment.publish_locked(b"x", None, None, |_| {}).unwrap();
        assert!(matches!(
            segment.publish_locked(b"x", Some(Duration::ZERO), None, |_| {}),
            Err(Error::Expired)
        ));
        assert!(lock.exists());
        assert!(cleanup(&name, ino, false).unwrap());
    }
}
