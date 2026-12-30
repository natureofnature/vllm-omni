// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Ordered pairs exchange two independent rights. Startup talks only
//! to the configured opposite contact. A probe itself never authorizes
//! data. The controller must bind each direction on its own rank.

use super::{packet::ERROR, Transfers};
use crate::control::{address, identifier, Channel};
use std::io;
use std::sync::OnceLock;
use std::time::Instant;

const HEADER: &[u8] = b"\xc1OMNI_PAIR\x01";
const START: u8 = 1;
const DATA: u8 = 2;
const ANSWER: u8 = 3;
const STOPPING: u8 = 4;
const WIDTH: usize = HEADER.len() + 2 + 64 + 2 * 32;

fn hex(value: &str, length: usize) -> bool {
    value.len() == length && value.bytes().all(|b| b.is_ascii_hexdigit())
}

fn denied() -> io::Error {
    io::Error::new(
        io::ErrorKind::PermissionDenied,
        "ordered transfer peer identity mismatch",
    )
}

pub struct Realm {
    identity: String,
    suffix: String,
    sending: bool,
    host: String,
    port: u16,
    peer: OnceLock<String>,
}

#[derive(Default)]
pub struct Rights {
    pub inbound: Option<Realm>,
    pub outbound: Option<Realm>,
}

impl Realm {
    pub fn new(
        identity: &str,
        source: u32,
        target: u32,
        sending: bool,
        host: &str,
        port: u16,
    ) -> io::Result<Self> {
        if !hex(identity, 64) || source.checked_add(1) != Some(target) || port == 0 {
            return Err(denied());
        }
        address(host, port)?;
        Ok(Self {
            identity: identity.to_owned(),
            suffix: format!("@{source}_{target}"),
            sending,
            host: host.to_owned(),
            port,
            peer: OnceLock::new(),
        })
    }

    pub fn sending(&self) -> bool {
        self.sending
    }
    pub fn ready(&self) -> bool {
        self.peer.get().is_some()
    }
    pub fn owns(&self, key: &str) -> bool {
        key.strip_prefix("omni_")
            .and_then(|id| id.strip_suffix(&self.suffix))
            .is_some_and(|id| hex(id, 64))
    }

    fn frame(&self, local: &str, peer: &str, kind: u8, data: &[u8]) -> io::Result<Vec<u8>> {
        if !hex(local, 32) || !hex(peer, 32) || local == peer {
            return Err(denied());
        }
        let mut wire = Vec::with_capacity(WIDTH + data.len());
        wire.extend_from_slice(HEADER);
        wire.push(kind);
        wire.push(u8::from(self.sending));
        wire.extend_from_slice(self.identity.as_bytes());
        wire.extend_from_slice(local.as_bytes());
        wire.extend_from_slice(peer.as_bytes());
        wire.extend_from_slice(data);
        Ok(wire)
    }

    fn exchange(
        &self,
        channel: &Channel,
        frame: &mut [u8],
        end: Instant,
        posted: &mut bool,
    ) -> io::Result<Vec<u8>> {
        let mut answer = channel.request_tracked(&self.host, self.port, frame, end, posted)?;
        if answer.get(HEADER.len()) == Some(&STOPPING) {
            frame[HEADER.len()] = STOPPING;
            if answer == frame[..WIDTH] {
                return Err(io::Error::new(
                    io::ErrorKind::ConnectionAborted,
                    "ordered transfer peer is stopping",
                ));
            }
            return Err(denied());
        }
        frame[HEADER.len()] = ANSWER;
        if !answer.starts_with(&frame[..WIDTH]) {
            return Err(denied());
        }
        Ok(answer.split_off(WIDTH))
    }

    pub fn authorize(
        &self,
        channel: &Channel,
        local: &str,
        contact: (&str, u16),
        peer: &str,
        end: Instant,
    ) -> io::Result<()> {
        if contact != (self.host.as_str(), self.port)
            || self.peer.get().is_some_and(|expected| expected != peer)
        {
            return Err(denied());
        }
        let nonce = identifier()?;
        let mut frame = self.frame(local, peer, START, nonce.as_bytes())?;
        if self.exchange(channel, &mut frame, end, &mut false)? != nonce.as_bytes() {
            return Err(denied());
        }
        if self.peer.get_or_init(|| peer.to_owned()) != peer {
            return Err(denied());
        }
        Ok(())
    }

    pub fn request(
        &self,
        channel: &Channel,
        local: &str,
        data: &[u8],
        end: Instant,
        posted: &mut bool,
    ) -> io::Result<Vec<u8>> {
        let peer = self.peer.get().ok_or_else(denied)?;
        let mut frame = self.frame(local, peer, DATA, data)?;
        self.exchange(channel, &mut frame, end, posted)
    }
}

impl Rights {
    pub fn direction(&self, sending: bool) -> Option<&Realm> {
        if sending {
            self.outbound.as_ref()
        } else {
            self.inbound.as_ref()
        }
    }

    pub fn respond(&self, table: &Transfers, wire: &[u8]) -> Vec<u8> {
        let Some(data) = wire
            .strip_prefix(HEADER)
            .filter(|d| d.len() >= WIDTH - HEADER.len())
        else {
            return ERROR.to_vec();
        };
        let Some(role) = (match data[1] {
            0 => self.outbound.as_ref(),
            1 => self.inbound.as_ref(),
            _ => None,
        }) else {
            return ERROR.to_vec();
        };
        let Ok(peer) = std::str::from_utf8(&data[66..98]) else {
            return ERROR.to_vec();
        };
        // Test the peer and the presence of the grant in the same
        // snapshot. A concurrent startup probe cannot authorize a frame
        // already received from a different incarnation.
        let authorized = role.peer.get();
        if role.identity.as_bytes() != &data[2..66]
            || !hex(peer, 32)
            || table.incarnation().as_bytes() != &data[98..130]
            || table.incarnation() == peer
            || authorized.is_some_and(|known| known != peer)
        {
            return ERROR.to_vec();
        }
        let body = &wire[WIDTH..];
        // Identify an orderly stop only to the correct peer. Stop opening
        // new operations, but keep the exact operation's status and fence
        // replies available while the SDK drains outstanding writes.
        if table.stopping()
            && (data[0] == START
                || (data[0] == DATA
                    && authorized.is_some()
                    && (!role.sending() || super::Offer::parse_query(body).is_some())))
        {
            let mut reply = wire[..WIDTH].to_owned();
            reply[HEADER.len()] = STOPPING;
            return reply;
        }
        let response = match data[0] {
            START if body.len() == 32 => body.to_vec(),
            DATA if authorized.is_some() => table.control(body, Some((role, peer))),
            _ => return ERROR.to_vec(),
        };
        let mut answer = Vec::with_capacity(WIDTH + response.len());
        answer.extend_from_slice(&wire[..WIDTH]);
        answer[HEADER.len()] = ANSWER;
        answer.extend_from_slice(&response);
        answer
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::control::transfer::{Arena, Job, Offer, Protocol, Request, Status, PAGE};
    use std::time::Duration;

    #[test]
    fn lost_pair_replies_preserve_the_claim_and_exactly_one_write() {
        exercise(None);
    }

    #[test]
    fn delayed_terminal_status_after_orderly_stop() {
        exercise(Some(Request::Poll));
        exercise(Some(Request::Fence));
    }

    fn exercise(drain: Option<Request>) {
        let mode = Protocol::MooncakeTcpV2;
        let open = || Transfers::new(Arena::new(2 * PAGE, 1).unwrap(), mode).unwrap();
        let (tx, rx) = (open(), open());
        let link = |sending| Realm::new(&"a".repeat(64), 0, 1, sending, "127.0.0.1", 1234).unwrap();
        let client = link(false);
        let role = link(true);
        let rights = Rights {
            inbound: None,
            outbound: Some(role),
        };
        let edge = rights.outbound.as_ref().unwrap();
        let ask = |data: &[u8]| {
            client
                .frame(rx.incarnation(), tx.incarnation(), DATA, data)
                .unwrap()
        };
        let key = format!("omni_{}@0_1", "b".repeat(64));
        let mut staged = tx.reserve_frame(&key, 31, "stream", 1).unwrap();
        staged.publish_if(|| true).unwrap();
        drop(staged);
        let query = ask(&Offer::query(&key).unwrap());
        assert_eq!(rights.respond(&tx, &query), ERROR);
        edge.peer.set(rx.incarnation().to_string()).unwrap();
        let wrong = ask(&Offer::query(&key.replace("@0_1", "@1_2")).unwrap());
        assert_eq!(&rights.respond(&tx, &wrong)[WIDTH..], ERROR);
        let offer = Offer::discover(&key, mode, &rights.respond(&tx, &query)[WIDTH..])
            .unwrap()
            .unwrap();
        let end = Instant::now() + Duration::from_secs(1);
        let op = rx
            .receive(offer, rx.allocate(31).unwrap(), 4321, 0x10000, end)
            .unwrap();
        let request = |kind| rights.respond(&tx, &ask(&op.request(kind).unwrap()));
        // Losing the PULL acknowledgement cannot start a second job.
        drop(request(Request::Pull));
        assert_eq!(
            op.status(&request(Request::Poll)[WIDTH..]),
            Some(Status::Pending)
        );
        assert!(matches!(tx.next(Duration::ZERO),Some(Job::Write(item)) if item==op));
        let incoming = link(false);
        incoming.peer.set(tx.incarnation().to_string()).unwrap();
        let reverse = Rights {
            inbound: Some(incoming),
            outbound: None,
        };
        let callback = edge
            .frame(
                tx.incarnation(),
                rx.incarnation(),
                DATA,
                &op.request(Request::Region).unwrap(),
            )
            .unwrap();
        let answer = reverse.respond(&rx, &callback);
        assert!(crate::control::transfer::Region::decode(&op, &answer[WIDTH..]).is_some());
        let permit = tx.begin(&op, end).unwrap();
        if drain.is_some() {
            tx.stop();
            assert_eq!(rights.respond(&tx, &query)[HEADER.len()], STOPPING);
            let mut stale = query.clone();
            stale[WIDTH - 1] ^= 1;
            assert_eq!(rights.respond(&tx, &stale), ERROR);
            assert_eq!(
                op.status(&request(Request::Fence)[WIDTH..]),
                Some(Status::Pending)
            );
        }
        permit.complete([3; 32]);
        assert_eq!(tx.usage().buffers, 0);
        assert_eq!(tx.stats().awaiting_status, 1);
        if let Some(kind) = drain {
            // Model a poll that reaches the producer after the SDK has
            // finished and released its source registration lease.
            std::thread::sleep(Duration::from_millis(40));
            assert_eq!(tx.stats().awaiting_status, 1);
            assert_eq!(
                op.status(&request(kind)[WIDTH..]),
                Some(Status::Complete([3; 32]))
            );
            assert_eq!(tx.stats().awaiting_status, 0);
        }
        // Lose the terminal reply too. A replay recovers that same proof.
        drop(request(Request::Poll));
        let proof = op.status(&request(Request::Pull)[WIDTH..]);
        assert_eq!(proof, Some(Status::Complete([3; 32])));
        assert!(rx.settle(&op, proof).is_some());
        assert!(rx.settle(&op, proof).is_none());
        assert!(tx.next(Duration::ZERO).is_none());
        assert_eq!(tx.stats().writes, 1);
    }
}
