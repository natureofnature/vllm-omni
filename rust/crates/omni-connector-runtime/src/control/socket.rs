// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Each socket lives entirely on one thread. A request socket is discarded
//! on every outcome so a timeout cannot poison the next request.

use super::MAX_METADATA;
use std::io;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc::{self, SyncSender},
    Arc,
};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const POLL_MS: i64 = 10;
const MAX_REQUEST: usize = 1 << 20;

pub fn address(host: &str, port: u16) -> io::Result<String> {
    if host.is_empty()
        || host.len() > 253
        || host.contains(['/', '?', '#', '@', '\0'])
        || host.contains(char::is_whitespace)
    {
        return Err(io::Error::other("invalid control host"));
    }
    let host = if host.contains(':') {
        let raw = host
            .strip_prefix('[')
            .and_then(|v| v.strip_suffix(']'))
            .unwrap_or(host);
        format!(
            "[{}]",
            raw.parse::<std::net::Ipv6Addr>()
                .map_err(io::Error::other)?
        )
    } else {
        host.to_owned()
    };
    let port = if port == 0 {
        "*".to_owned()
    } else {
        port.to_string()
    };
    Ok(format!("tcp://{host}:{port}"))
}

fn zmq_error(error: zmq::Error) -> io::Error {
    match error {
        zmq::Error::EAGAIN => io::ErrorKind::TimedOut.into(),
        _ => io::Error::other(error.to_string()),
    }
}

fn wait(socket: &zmq::Socket, events: zmq::PollEvents, deadline: Instant) -> io::Result<()> {
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(io::ErrorKind::TimedOut.into());
        }
        let millis = remaining.as_millis().clamp(1, 1000) as i64;
        match socket.poll(events, millis) {
            Ok(0) | Err(zmq::Error::EINTR) => continue,
            // The poll granularity is milliseconds. Readiness may be
            // reported after a sub-millisecond deadline has already passed.
            Ok(_) => return before_deadline(deadline),
            Err(e) => return Err(zmq_error(e)),
        }
    }
}

fn before_deadline(deadline: Instant) -> io::Result<()> {
    if Instant::now() >= deadline {
        Err(io::ErrorKind::TimedOut.into())
    } else {
        Ok(())
    }
}

// Retry in place to retain the correct position in a multipart request.
fn frame(socket: &zmq::Socket, stop: &AtomicBool) -> io::Result<Option<zmq::Message>> {
    while !stop.load(Ordering::Acquire) {
        match socket.recv_msg(zmq::DONTWAIT) {
            Ok(frame) => return Ok(Some(frame)),
            Err(zmq::Error::EINTR) => continue,
            Err(zmq::Error::EAGAIN) => match socket.poll(zmq::POLLIN, POLL_MS) {
                Ok(_) | Err(zmq::Error::EINTR) => continue,
                Err(err) => return Err(zmq_error(err)),
            },
            Err(err) => return Err(zmq_error(err)),
        }
    }
    Ok(None)
}

#[derive(Clone)]
pub struct Channel {
    pid: u32,
    context: Option<zmq::Context>,
}

impl Default for Channel {
    fn default() -> Self {
        Self {
            pid: std::process::id(),
            context: Some(zmq::Context::new()),
        }
    }
}

impl Drop for Channel {
    fn drop(&mut self) {
        if self.pid != std::process::id() {
            // The inherited context belongs to threads that no longer
            // exist. Neither termination nor a join is valid in the child.
            std::mem::forget(self.context.take());
        }
    }
}

impl Channel {
    fn socket(&self, kind: zmq::SocketType, max: usize, addr: &str) -> io::Result<zmq::Socket> {
        if self.pid != std::process::id() {
            return Err(io::Error::other(
                "control context cannot be reused after fork",
            ));
        }
        let socket = self
            .context
            .as_ref()
            .expect("live channel")
            .socket(kind)
            .map_err(zmq_error)?;
        socket.set_linger(0).map_err(zmq_error)?;
        // HWM counts messages per peer. MAXMSGSIZE is a per-frame limit.
        socket.set_rcvhwm(8).map_err(zmq_error)?;
        socket.set_maxmsgsize(max as i64).map_err(zmq_error)?;
        socket
            .set_ipv6(addr.starts_with("tcp://["))
            .map_err(zmq_error)?;
        Ok(socket)
    }

    pub fn request(
        &self,
        host: &str,
        port: u16,
        data: &[u8],
        deadline: Instant,
    ) -> io::Result<Vec<u8>> {
        self.request_tracked(host, port, data, deadline, &mut false)
    }

    /// A failed connect or pre-send expiry cannot have acquired a lease.
    /// A sent GET with a lost reply requires exact claim reconciliation.
    pub fn request_tracked(
        &self,
        host: &str,
        port: u16,
        data: &[u8],
        deadline: Instant,
        sent: &mut bool,
    ) -> io::Result<Vec<u8>> {
        *sent = false;
        if port == 0 || data.len() > MAX_REQUEST {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        before_deadline(deadline)?;
        let addr = address(host, port)?;
        let socket = self.socket(zmq::REQ, MAX_METADATA, &addr)?;
        socket.set_immediate(true).map_err(zmq_error)?;
        socket.connect(&addr).map_err(zmq_error)?;
        wait(&socket, zmq::POLLOUT, deadline)?;
        socket.send(data, zmq::DONTWAIT).map_err(zmq_error)?;
        *sent = true;
        wait(&socket, zmq::POLLIN, deadline)?;
        let reply = socket.recv_bytes(zmq::DONTWAIT).map_err(zmq_error)?;
        if socket.get_rcvmore().map_err(zmq_error)? {
            return Err(io::Error::other("unexpected multipart control reply"));
        }
        drop(socket);
        before_deadline(deadline)?;
        Ok(reply)
    }

    pub fn listen<F>(&self, host: &str, port: u16, handle: F) -> io::Result<Listener>
    where
        F: FnMut(&[u8]) -> Vec<u8> + Send + 'static,
    {
        if self.pid != std::process::id() {
            return Err(io::Error::other("control channel inherited across fork"));
        }
        let addr = address(host, port)?;
        let channel = self.clone();
        let stopped = Arc::new(AtomicBool::new(false));
        let done = Arc::clone(&stopped);
        let (tx, rx) = mpsc::sync_channel(1);
        let worker = thread::Builder::new()
            .name("omni-control".to_owned())
            .spawn(move || {
                let result = channel.serve(&addr, &done, &tx, handle);
                if let Err(err) = &result {
                    let _ = tx.try_send(Err(io::Error::other(err.to_string())));
                }
                result
            })?;
        let mut listener = Listener {
            pid: self.pid,
            port: 0,
            stopped,
            worker: Some(worker),
        };
        listener.port = rx
            .recv_timeout(Duration::from_secs(5))
            .map_err(io::Error::other)??;
        Ok(listener)
    }

    fn serve<F>(
        &self,
        addr: &str,
        stop: &AtomicBool,
        startup: &SyncSender<io::Result<u16>>,
        mut handle: F,
    ) -> io::Result<()>
    where
        F: FnMut(&[u8]) -> Vec<u8>,
    {
        let socket = self.socket(zmq::ROUTER, MAX_REQUEST, addr)?;
        socket.set_sndtimeo(POLL_MS as i32).map_err(zmq_error)?;
        socket.bind(addr).map_err(zmq_error)?;
        let bound = socket
            .get_last_endpoint()
            .map_err(zmq_error)?
            .map_err(|_| io::Error::other("invalid bound endpoint"))?;
        let port = bound
            .rsplit_once(':')
            .and_then(|(_, p)| p.parse().ok())
            .ok_or_else(|| io::Error::other("missing bound control port"))?;
        if startup.send(Ok(port)).is_err() {
            return Ok(());
        }
        while !stop.load(Ordering::Acquire) {
            let Some(identity) = frame(&socket, stop)? else {
                return Ok(());
            };
            if !identity.get_more() {
                continue;
            }
            let Some(delimiter) = frame(&socket, stop)? else {
                return Ok(());
            };
            if !delimiter.get_more() {
                continue;
            }
            let Some(mut payload) = frame(&socket, stop)? else {
                return Ok(());
            };
            let mut malformed = !delimiter.is_empty();
            while payload.get_more() {
                let Some(next) = frame(&socket, stop)? else {
                    return Ok(());
                };
                payload = next;
                malformed = true;
            }
            if malformed {
                continue;
            }
            let reply = handle(&payload);
            // A vanished reader may already have acquired a claim. Never
            // retract it merely because the reply could not be delivered.
            let _ = socket.send_multipart([&identity[..], b"", reply.as_slice()], 0);
        }
        Ok(())
    }
}

pub struct Listener {
    pid: u32,
    pub port: u16,
    stopped: Arc<AtomicBool>,
    worker: Option<JoinHandle<io::Result<()>>>,
}

impl Listener {
    pub fn is_running(&self) -> bool {
        self.pid == std::process::id() && self.worker.as_ref().is_some_and(|w| !w.is_finished())
    }

    pub fn close(&mut self) -> io::Result<()> {
        if self.pid != std::process::id() {
            return Err(io::Error::other("control listener inherited across fork"));
        }
        self.stopped.store(true, Ordering::Release);
        if let Some(worker) = self.worker.take() {
            worker
                .join()
                .map_err(|_| io::Error::other("control listener panicked"))??;
        }
        Ok(())
    }
}

impl Drop for Listener {
    fn drop(&mut self) {
        if self.pid != std::process::id() {
            std::mem::forget(self.worker.take());
            return;
        }
        self.stopped.store(true, Ordering::Release);
    }
}

#[cfg(test)]
#[test]
fn inherited_listener_does_not_touch_the_parent_thread() {
    let channel = Channel::default();
    let mut listener = channel.listen("127.0.0.1", 0, |_| vec![]).unwrap();
    let parent = listener.pid;
    listener.pid = 0;
    assert!(!listener.is_running());
    assert!(listener.close().is_err());
    assert!(!listener.stopped.load(Ordering::Acquire));
    listener.pid = parent;
    assert!(listener.is_running());
    listener.close().unwrap();
}
