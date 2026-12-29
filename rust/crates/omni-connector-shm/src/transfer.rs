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
        let name = CString::new(format!("/{}", self.name)).expect("validated digest");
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

    fn publish_locked(&self, bytes: &[u8], deadline: Deadline) -> Result<u64, Error> {
        let _guard = self.acquire(true)?;
        // Keep the POSIX final name invisible until all bytes have
        // been written, even if the writer is killed inside write_all.
        self.publish_atomic(bytes, deadline).inspect_err(|_| {
            if matches!(self.path.try_exists(), Ok(false)) {
                self.remove_lock();
            }
        })
    }

    fn publish_atomic(&self, bytes: &[u8], deadline: Deadline) -> Result<u64, Error> {
        let mut file = OpenOptions::new()
            .write(true)
            .mode(0o600)
            .custom_flags(libc::O_TMPFILE)
            .open(ROOT)?;
        file.write_all(bytes)?;
        let ino = file.metadata()?.ino();
        check_deadline(deadline)?;
        link_anonymous(&file, &self.path)?;
        Ok(ino)
    }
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

/// Returns the published inode for exact cleanup. A successful return commits
/// even if the peer has already claimed the file.
pub fn publish(name: &str, bytes: &[u8], deadline: Deadline) -> Result<u64, Error> {
    check_deadline(deadline)?;
    if bytes.is_empty() {
        return Err(io::Error::from(io::ErrorKind::InvalidInput).into());
    }
    let segment = Segment::parse(name)?;
    if segment.lock.is_some() {
        segment.publish_locked(bytes, deadline)
    } else {
        segment.publish_atomic(bytes, deadline)
    }
}

pub fn claim(name: &str, size: Option<usize>, deadline: Deadline) -> Result<Vec<u8>, Error> {
    check_deadline(deadline)?;
    let segment = Segment::parse(name)?;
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
    fs::remove_file(&segment.path).map_err(before_claim)?;
    segment.remove_lock();
    // Destructive claim won. Never convert a later failure to a miss.
    let len = info.len() as usize;
    if len == 0 || size.is_some_and(|expected| expected != len) {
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

pub(crate) fn cleanup(name: &str, ino: u64) -> io::Result<bool> {
    let segment = Segment::parse(name)?;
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
            segment.publish_locked(b"x", Some(Duration::ZERO)),
            Err(Error::Expired)
        ));
        assert!(!lock.exists());
        let ino = segment.publish_locked(b"x", None).unwrap();
        assert!(matches!(
            segment.publish_locked(b"x", Some(Duration::ZERO)),
            Err(Error::Expired)
        ));
        assert!(lock.exists());
        assert!(cleanup(&name, ino).unwrap());
    }
}
