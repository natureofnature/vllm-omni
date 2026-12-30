// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Native one-way READ control for registered device pools. A claim pins
//! one source generation until the receiver confirms that the exact
//! operation has ended. A timeout alone never confirms quiescence.
mod auth;
mod packet;
mod sources;

use super::{identifier, Channel};
pub use auth::{Credential, EdgeKey};
pub use packet::{Claim, Descriptor, Offer, Region, Registration};
pub use sources::{Activity, Reservation, Sources};
use std::io;
use std::sync::OnceLock;
use std::time::Instant;

/// Addresses come only from launcher configuration. Bind the authenticated
/// peer and registration on first use. A restarted peer needs a new pair.
pub struct Peer {
    channel: Channel,
    auth: Credential,
    receiver: String,
    host: String,
    port: u16,
    producer: OnceLock<String>,
    registration: OnceLock<Registration>,
}

impl Peer {
    pub fn new(auth: Credential, host: String, port: u16) -> io::Result<Self> {
        Self::with_receiver(auth, host, port, identifier()?)
    }

    pub fn with_receiver(
        auth: Credential,
        host: String,
        port: u16,
        receiver: String,
    ) -> io::Result<Self> {
        super::address(&host, port)?;
        if port == 0 || receiver.len() != 32 || !receiver.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(packet::malformed());
        }
        Ok(Self {
            channel: Channel::default(),
            auth,
            receiver,
            host,
            port,
            producer: OnceLock::new(),
            registration: OnceLock::new(),
        })
    }

    fn call(&self, data: &[u8], end: Instant, sent: &mut bool) -> io::Result<Vec<u8>> {
        let request = self.auth.request(data)?;
        let reply = self
            .channel
            .request_tracked(&self.host, self.port, &request, end, sent)?;
        match self.auth.answer(&request, &reply)? {
            // A verified refusal of this single request is definitive.
            // A missing or malformed acknowledgement remains ambiguous.
            [packet::CLOSED] => {
                *sent = false;
                Err(io::ErrorKind::ConnectionAborted.into())
            }
            [packet::REJECTED] => {
                *sent = false;
                Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "READ generation or peer changed",
                ))
            }
            body => Ok(body.to_vec()),
        }
    }

    pub fn verify_peer(&self, end: Instant) -> io::Result<&str> {
        let data = self.call(&[packet::HELLO], end, &mut false)?;
        let producer = packet::parse_hello(&data).ok_or_else(packet::malformed)?;
        let pinned = self.producer.get_or_init(|| producer.clone());
        if *pinned != producer || self.receiver == producer {
            return Err(packet::malformed());
        }
        Ok(pinned)
    }

    /// The peer contact is fixed at construction. A bind authorizes
    /// exactly one producer incarnation and one local receiver.
    pub fn authorize(&self, producer: &str, end: Instant) -> io::Result<()> {
        if producer == self.receiver || self.producer.get().is_some_and(|p| p != producer) {
            return Err(packet::malformed());
        }
        let request = self.auth.challenge(producer, &self.receiver)?;
        let reply = self.channel.request(&self.host, self.port, &request, end)?;
        self.auth.verify_peer(&request, &reply)?;
        if self.producer.get_or_init(|| producer.to_owned()) != producer {
            return Err(packet::malformed());
        }
        Ok(())
    }

    pub fn authorized(&self) -> bool {
        self.producer.get().is_some()
    }

    pub fn discover(&self, key: &str, end: Instant) -> io::Result<Option<Offer>> {
        let producer = match self.producer.get() {
            Some(p) => p.as_str(),
            None => self.verify_peer(end)?,
        };
        let data = self.call(&packet::query(key, producer)?, end, &mut false)?;
        Offer::discover(&data, key, producer)
    }

    pub fn prepare(&self, offer: Offer) -> io::Result<Claim> {
        if self.producer.get() != Some(&offer.producer) {
            return Err(packet::malformed());
        }
        Claim::new(offer, &self.receiver)
    }

    /// If this returns an error after dispatch, release the same claim
    /// when and only when it is known no SDK submission can follow it.
    pub fn acquire(&self, claim: &Claim, end: Instant, sent: &mut bool) -> io::Result<Region> {
        let reply = self.call(&claim.request(packet::CLAIM)?, end, sent)?;
        let region = Region::decode(&reply, claim.offer.size)?;
        if self
            .registration
            .get_or_init(|| region.registration.clone())
            != &region.registration
        {
            return Err(packet::malformed());
        }
        Ok(region)
    }

    pub fn release(&self, claim: &Claim, end: Instant) -> io::Result<()> {
        let answer = self.call(&claim.request(packet::RELEASE)?, end, &mut false)?;
        if answer != [packet::ACK] {
            return Err(packet::malformed());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
