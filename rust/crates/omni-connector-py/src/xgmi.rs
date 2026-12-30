// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Linux lifetime guard for one supervised importer/exporter. The thread
//! owns duplicate descriptors and can finish shutdown without the Python GIL.

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use std::fs;
use std::io::{self, Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::net::UnixStream;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU8, Ordering::*};
use std::sync::{Arc, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

const PREPARED: u8 = 0;
const ACTIVE: u8 = 1;
const DRAIN: u8 = 2;
const STEP: Duration = Duration::from_millis(10);
const GRACE: Duration = Duration::from_secs(6);
static STOP: AtomicBool = AtomicBool::new(false);
static LIFETIME: OnceLock<Arc<Authority>> = OnceLock::new();
static MEMBERS: OnceLock<[u32; 3]> = OnceLock::new();
static OPENED: AtomicBool = AtomicBool::new(false);
static EXPOSED: AtomicBool = AtomicBool::new(false);

pub(crate) fn live() -> bool {
    LIFETIME.get().is_some_and(|g| {
        g.owner == std::process::id() && g.phase.load(Acquire) == ACTIVE && !STOP.load(Acquire)
    })
}

pub(crate) fn open(stage: u32, scope: &str) -> PyResult<()> {
    if !live()
        || !LIFETIME
            .get()
            .is_some_and(|g| g.stage == stage && g.scope == scope)
        || OPENED.swap(true, AcqRel)
    {
        return Err(invalid());
    }
    Ok(())
}

pub(crate) fn member(stage: u32) -> PyResult<u32> {
    MEMBERS
        .get()
        .and_then(|pids| pids.get(stage as usize))
        .copied()
        .filter(|_| live())
        .ok_or_else(invalid)
}

pub(crate) fn expose() -> bool {
    if !live() {
        return false;
    }
    EXPOSED.store(true, Release);
    true
}

pub(crate) fn exposed() -> bool {
    EXPOSED.load(Acquire)
}

struct Authority {
    owner: u32,
    stage: u32,
    scope: String,
    phase: AtomicU8,
    can_cleanup: AtomicBool,
    result: AtomicI32,
}

extern "C" fn stop(_: libc::c_int) {
    STOP.store(true, Release);
}

fn invalid() -> PyErr {
    PyRuntimeError::new_err("invalid XGMI worker supervision")
}

fn duplicate(fd: RawFd) -> io::Result<OwnedFd> {
    // SAFETY: F_DUPFD_CLOEXEC returns a distinct descriptor owned here.
    let owned = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 3) };
    if owned < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: owned is a new live descriptor, with no other owner.
    Ok(unsafe { OwnedFd::from_raw_fd(owned) })
}

fn events(fd: &impl AsRawFd) -> i16 {
    let mut p = libc::pollfd {
        fd: fd.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    // SAFETY: p is writable for exactly one pollfd.
    if unsafe { libc::poll(&mut p, 1, 0) } < 0 {
        return libc::POLLERR;
    }
    p.revents
}

fn field(file: &str, name: &str) -> PyResult<u32> {
    fs::read_to_string(file)?
        .lines()
        .find_map(|line| line.strip_prefix(name)?.trim().parse().ok())
        .ok_or_else(invalid)
}

fn pidfd(fd: RawFd, expected: u32) -> PyResult<OwnedFd> {
    let owned = duplicate(fd)?;
    let desc = owned.as_raw_fd();
    if expected <= 1
        || fs::read_link(format!("/proc/self/fd/{desc}"))?.as_os_str() != "anon_inode:[pidfd]"
        || field(&format!("/proc/self/fdinfo/{desc}"), "Pid:")? != expected
        || events(&owned) != 0
    {
        return Err(invalid());
    }
    Ok(owned)
}

fn signal(fd: &OwnedFd, signum: i32) -> io::Result<()> {
    // SAFETY: validated live pidfd, no custom siginfo, flags zero.
    let rc = unsafe {
        libc::syscall(
            libc::SYS_pidfd_send_signal,
            fd.as_raw_fd(),
            signum,
            std::ptr::null::<libc::siginfo_t>(),
            0u32,
        )
    };
    if rc < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

fn wait_importer(peer: &OwnedFd, channel: &mut UnixStream) {
    let mut deadline = Instant::now() + GRACE + Duration::from_secs(1);
    while events(peer) & libc::POLLIN == 0 {
        if Instant::now() >= deadline {
            // Stderr can be full or broken after controller death. This
            // socket is nonblocking, and a failed report never permits exit.
            let _ = channel.write(b"F");
            let _ = signal(peer, libc::SIGKILL);
            deadline = Instant::now() + Duration::from_secs(1);
        }
        thread::sleep(STEP);
    }
}

impl Authority {
    fn grant(&self, socket: &mut UnixStream, seen: &[u32]) -> bool {
        // G, then the supervisor's three verified pidfd identities, in
        // stage order. A trailing byte detects oversized SEQPACKETs.
        let mut data = [0u8; 14];
        if socket.read(&mut data).ok() != Some(13) || data[0] != b'G' {
            return false;
        }
        let members: [u32; 3] = std::array::from_fn(|index| {
            let i = index * 4 + 1;
            u32::from_le_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]])
        });
        members
            .iter()
            .enumerate()
            .all(|(i, p)| *p > 1 && *p != seen[1] && !members[..i].contains(p))
            && members[self.stage as usize] == self.owner
            && members[self.stage as usize + 1..]
                .iter()
                .rev()
                .eq(seen[2..].iter())
            && MEMBERS.set(members).is_ok()
    }

    fn watch(
        &self,
        mut socket: UnixStream,
        parent: OwnedFd,
        downstream: Vec<OwnedFd>,
        seen: &[u32],
    ) -> ! {
        while !STOP.load(Acquire)
            && events(&parent) == 0
            && downstream.iter().all(|p| events(p) == 0)
        {
            let ready = events(&socket);
            if ready != 0
                && (ready != libc::POLLIN
                    || !self.grant(&mut socket, seen)
                    || self
                        .phase
                        .compare_exchange(PREPARED, ACTIVE, AcqRel, Acquire)
                        .is_err())
            {
                break;
            }
            thread::sleep(STEP);
        }
        self.phase.store(DRAIN, Release);
        let _ = socket.write(b"S");
        // Even if the parent has disappeared or the GIL is stuck, wait
        // for every downstream process in farthest-first order.
        for peer in &downstream {
            wait_importer(peer, &mut socket);
        }
        self.can_cleanup.store(true, Release);
        let deadline = Instant::now() + GRACE;
        while self.result.load(Acquire) < 0 && Instant::now() < deadline {
            thread::sleep(STEP);
        }
        let code = self.result.load(Acquire);
        // SAFETY: this process is a dedicated worker. Exporter resources
        // must never enter Python or C++ finalizers after exposure.
        unsafe { libc::_exit(if code < 0 { 124 } else { code }) }
    }
}

#[pyclass(frozen)]
pub(crate) struct Guard(Arc<Authority>);

#[pymethods]
impl Guard {
    fn wait_for_grant(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| {
            while self.0.phase.load(Acquire) == PREPARED {
                thread::sleep(STEP);
            }
        });
        if !self.active(self.0.stage, &self.0.scope) {
            return Err(invalid());
        }
        Ok(())
    }

    fn active(&self, stage: u32, scope: &str) -> bool {
        self.0.owner == std::process::id()
            && self.0.stage == stage
            && self.0.scope == scope
            && !STOP.load(Acquire)
            && self.0.phase.load(Acquire) == ACTIVE
    }

    fn wait_for_drain(&self, py: Python<'_>) {
        py.detach(|| {
            while self.0.phase.load(Acquire) != DRAIN {
                thread::sleep(STEP);
            }
        });
    }

    fn request_drain(&self) {
        STOP.store(true, Release);
    }

    fn before_cleanup(&self, py: Python<'_>) {
        self.request_drain();
        py.detach(|| {
            while !self.0.can_cleanup.load(Acquire) {
                thread::sleep(STEP);
            }
        });
    }

    fn park(&self, py: Python<'_>, failed: bool) {
        self.0.result.store(i32::from(failed), Release);
        STOP.store(true, Release);
        py.detach(|| loop {
            thread::park();
        })
    }
}

#[pyfunction]
pub(crate) fn _attest_xgmi(
    stage: u32,
    scope: String,
    channel: RawFd,
    supervisor: RawFd,
    peers: Vec<(u32, RawFd)>,
) -> PyResult<Guard> {
    // SAFETY: queries for the current process, with no pointer arguments.
    let (parent, sid) = unsafe { (libc::getppid() as u32, libc::getsid(0)) };
    let owner = std::process::id();
    if sid as u32 != owner || stage > 2 || peers.len() != 2 - stage as usize || scope.is_empty() {
        return Err(invalid());
    }
    let parent_fd = pidfd(supervisor, parent)?;
    let socket = UnixStream::from(duplicate(channel)?);
    let mut cred = libc::ucred {
        pid: 0,
        uid: 0,
        gid: 0,
    };
    let mut len = std::mem::size_of_val(&cred) as libc::socklen_t;
    // SAFETY: kernel writes at most the length of the supplied ucred.
    let rc = unsafe {
        libc::getsockopt(
            socket.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_PEERCRED,
            (&mut cred as *mut libc::ucred).cast(),
            &mut len,
        )
    };
    if rc != 0 || cred.pid as u32 != parent || len as usize != std::mem::size_of_val(&cred) {
        return Err(invalid());
    }
    socket.set_nonblocking(true)?;
    let mut downstream = Vec::new();
    let mut seen = vec![owner, parent];
    for (pid, raw) in peers {
        let fd = pidfd(raw, pid)?;
        if seen.contains(&pid) || field(&format!("/proc/{pid}/status"), "PPid:")? != parent {
            return Err(invalid());
        }
        signal(&fd, 0)?;
        downstream.push(fd);
        seen.push(pid);
    }
    let state = Arc::new(Authority {
        owner,
        stage,
        scope,
        phase: AtomicU8::new(PREPARED),
        can_cleanup: AtomicBool::new(false),
        result: AtomicI32::new(-1),
    });
    LIFETIME.set(state.clone()).map_err(|_| invalid())?;
    for sig in [libc::SIGTERM, libc::SIGINT] {
        // SAFETY: the process-lifetime C handler stores one atomic flag.
        if unsafe { libc::signal(sig, stop as *const () as libc::sighandler_t) } == libc::SIG_ERR {
            return Err(io::Error::last_os_error().into());
        }
    }
    let watch = state.clone();
    thread::Builder::new()
        .name("omni-xgmi-guard".into())
        .spawn(move || watch.watch(socket, parent_fd, downstream, &seen))?;
    Ok(Guard(state))
}
