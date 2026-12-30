// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Authentication for one direction of one deployment edge. This does
//! not encrypt network traffic or authorize the SDK's transport.
use hmac::{Hmac, Mac};
use sha2::{Digest, Sha256};
use std::io;

type Key = Hmac<Sha256>;
const VERSION: &[u8] = b"\xc1OMNI_READ\x01";
const QUERY: u8 = 1;
const REPLY: u8 = 2;
const CHALLENGE: u8 = 3;
const PROOF: u8 = 4;
const TAG: usize = 32;
const NONCE: usize = 16;
const LIMIT: usize = 512 * 1024;

#[derive(Clone)]
pub struct Credential {
    key: Key,
}

fn invalid() -> io::Error {
    io::Error::new(
        io::ErrorKind::PermissionDenied,
        "native READ peer or operation mismatch",
    )
}

fn sized(mac: &mut Key, bytes: &[u8]) {
    mac.update(&(bytes.len() as u64).to_be_bytes());
    mac.update(bytes);
}

/// Compared only inside the worker before either leg opens. Do not make
/// this type printable or put its contents into route fingerprints.
#[derive(PartialEq, Eq)]
pub struct EdgeKey([u8; 32]);

impl EdgeKey {
    /// Only a variable name is part of the serialized stage configuration.
    /// The value is never included in a route digest, diagnostic or receipt.
    pub fn from_env(variable: &str) -> io::Result<Self> {
        if !variable.starts_with("VLLM_OMNI_READ_KEY_")
            || variable.len() > 96
            || !variable
                .bytes()
                .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == b'_')
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid native READ credential variable name",
            ));
        }
        let missing = || {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("set {variable} to an independent 32-byte hex key for this edge"),
            )
        };
        let hex = std::env::var(variable).map_err(|_| missing())?;
        if hex.len() != 64 || !hex.bytes().all(|c| c.is_ascii_hexdigit()) {
            return Err(missing());
        }
        let mut raw = [0u8; 32];
        for (i, slot) in raw.iter_mut().enumerate() {
            *slot = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).map_err(|_| missing())?;
        }
        if raw.iter().all(|b| *b == raw[0]) {
            return Err(missing());
        }
        Ok(Self(raw))
    }

    pub fn bind(&self, binding: &[&[u8]]) -> Credential {
        Credential::new(&self.0, binding)
    }
}

impl Credential {
    pub fn from_env(variable: &str, binding: &[&[u8]]) -> io::Result<Self> {
        Ok(EdgeKey::from_env(variable)?.bind(binding))
    }

    fn new(raw: &[u8; 32], binding: &[&[u8]]) -> Self {
        let mut key = Key::new_from_slice(raw).expect("HMAC-SHA256 accepts a 32-byte key");
        sized(&mut key, VERSION);
        sized(&mut key, &(binding.len() as u64).to_be_bytes());
        for part in binding {
            sized(&mut key, part);
        }
        Self { key }
    }

    fn context(&self, kind: u8, request: &[u8]) -> Key {
        let mut mac = self.key.clone();
        mac.update(&[kind]);
        mac.update(&Sha256::digest(request));
        mac
    }

    fn seal(&self, kind: u8, request: &[u8], data: &[u8]) -> io::Result<Vec<u8>> {
        if data.len() > LIMIT {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let mut nonce = [0u8; NONCE];
        getrandom::fill(&mut nonce).map_err(|_| io::Error::other("cannot generate READ nonce"))?;
        let mut frame = Vec::with_capacity(VERSION.len() + NONCE + 4 + data.len() + TAG);
        frame.extend_from_slice(VERSION);
        frame.extend_from_slice(&nonce);
        frame.extend_from_slice(&(data.len() as u32).to_be_bytes());
        frame.extend_from_slice(data);
        let mut mac = self.context(kind, request);
        mac.update(&frame);
        frame.extend_from_slice(&mac.finalize().into_bytes());
        Ok(frame)
    }

    fn verify<'a>(&self, kind: u8, request: &[u8], frame: &'a [u8]) -> io::Result<&'a [u8]> {
        let prefix = VERSION.len() + NONCE + 4;
        if !(prefix + TAG..=prefix + TAG + LIMIT).contains(&frame.len()) {
            return Err(invalid());
        }
        let (signed, tag) = frame.split_at(frame.len() - TAG);
        let mut mac = self.context(kind, request);
        mac.update(signed);
        mac.verify_slice(tag).map_err(|_| invalid())?;
        let (header, body) = signed.split_at(prefix);
        if !header.starts_with(VERSION) || !header.ends_with(&(body.len() as u32).to_be_bytes()) {
            return Err(invalid());
        }
        Ok(body)
    }

    pub(super) fn request(&self, data: &[u8]) -> io::Result<Vec<u8>> {
        self.seal(QUERY, &[], data)
    }

    /// Handshake requests and replies have distinct MAC domains. The
    /// clear routing byte only selects the verifier, never an operation.
    pub(super) fn challenge(&self, producer: &str, receiver: &str) -> io::Result<Vec<u8>> {
        if ![producer, receiver]
            .iter()
            .all(|v| v.len() == 32 && v.bytes().all(|b| b.is_ascii_hexdigit()))
        {
            return Err(invalid());
        }
        let mut request = self.seal(
            CHALLENGE,
            &[],
            &[producer.as_bytes(), receiver.as_bytes()].concat(),
        )?;
        request.insert(0, CHALLENGE);
        Ok(request)
    }

    pub(super) fn verify_peer(&self, request: &[u8], reply: &[u8]) -> io::Result<()> {
        if self.verify(PROOF, request, reply)? != b"bound" {
            return Err(invalid());
        }
        Ok(())
    }

    pub(super) fn respond_challenge(
        &self,
        request: &[u8],
        accept: impl FnOnce(&str, &str) -> bool,
    ) -> Option<Vec<u8>> {
        let frame = request.strip_prefix(&[CHALLENGE])?;
        let reply = || -> io::Result<Vec<u8>> {
            let data = self.verify(CHALLENGE, &[], frame)?;
            if data.len() != 64 || !data.iter().all(u8::is_ascii_hexdigit) {
                return Err(invalid());
            }
            let (sender, receiver) = data.split_at(32);
            if !accept(
                std::str::from_utf8(sender).map_err(|_| invalid())?,
                std::str::from_utf8(receiver).map_err(|_| invalid())?,
            ) {
                return Err(invalid());
            }
            self.seal(PROOF, request, b"bound")
        };
        Some(reply().unwrap_or_default())
    }
    pub(super) fn answer<'a>(&self, request: &[u8], reply: &'a [u8]) -> io::Result<&'a [u8]> {
        self.verify(REPLY, request, reply)
    }
    pub(super) fn respond(
        &self,
        request: &[u8],
        handler: impl FnOnce(&[u8]) -> io::Result<Vec<u8>>,
    ) -> Vec<u8> {
        let Ok(body) = self.verify(QUERY, &[], request) else {
            return vec![];
        };
        handler(body)
            .and_then(|reply| self.seal(REPLY, request, &reply))
            .unwrap_or_default()
    }
}

#[cfg(test)]
impl Credential {
    pub(super) fn sample(binding: &[&[u8]]) -> Self {
        Self::new(&[37; 32], binding)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_before_parsing_and_bind_both_directions_to_the_request() {
        let edge = Credential::sample(&[b"scope", b"0", b"1"]);
        let other = Credential::sample(&[b"scope0", b"1"]);
        let forged = Credential::new(&[22; 32], &[b"scope", b"0", b"1"]);
        let request = edge.request(b"claim").unwrap();
        let reply = edge.respond(&request, |data| Ok(data.to_vec()));
        assert_eq!(edge.answer(&request, &reply).unwrap(), b"claim");
        assert!(edge
            .answer(&edge.request(b"claim").unwrap(), &reply)
            .is_err());
        assert!(edge.answer(&request, &request).is_err());
        let reject = |_: &[u8]| -> io::Result<Vec<u8>> {
            panic!("unauthenticated body reached read handler")
        };
        assert!(edge.respond(&reply, reject).is_empty());
        assert!(other.respond(&request, reject).is_empty());
        assert!(forged.respond(&request, reject).is_empty());
        for i in 0..request.len() {
            assert!(edge.respond(&request[..i], reject).is_empty());
            let mut bit = request.clone();
            bit[i] ^= 1;
            assert!(edge.respond(&bit, reject).is_empty());
        }
    }
}
