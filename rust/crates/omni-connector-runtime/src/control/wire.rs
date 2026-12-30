// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Named MessagePack fields compatible with Python NixlConnector.

use rmp::{decode as read, encode as write};
use std::io;

const GET: &[u8] = b"nixl_get_meta";
const DONE: &[u8] = b"nixl_xfer_done";
pub const NOT_FOUND: &[u8] = b"nixl_meta_not_found";
pub const ACK: &[u8] = b"nixl_ack";
pub const MAX_METADATA: usize = 16 << 20;
pub(super) const MAX_KEY: usize = 8192;
pub(super) const MAX_ID: usize = 128;
const DISCOVERED: &[u8] = b"nixl_generation";

pub fn identifier() -> io::Result<String> {
    let mut random = [0u8; 16];
    getrandom::fill(&mut random).map_err(|e| io::Error::other(e.to_string()))?;
    Ok(format!("{:032x}", u128::from_ne_bytes(random)))
}

pub(super) fn text<'a>(data: &mut &'a [u8], max: usize) -> Option<&'a str> {
    let n = read::read_str_len(data).ok()? as usize;
    if n == 0 || n > max || n > data.len() {
        return None;
    }
    let (value, rest) = data.split_at(n);
    *data = rest;
    std::str::from_utf8(value).ok()
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Query {
    pub key: String,
    pub generation: Option<String>,
    pub claim_id: String,
}

impl Query {
    pub fn new(key: &str, generation: Option<String>) -> io::Result<Self> {
        if !valid_key(key)
            || generation
                .as_deref()
                .is_some_and(|g| g.is_empty() || g.len() > MAX_ID)
        {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        Ok(Self {
            key: key.to_owned(),
            generation,
            claim_id: identifier()?,
        })
    }

    pub fn encode(&self, done: bool) -> io::Result<Vec<u8>> {
        let mut data = Vec::with_capacity(self.key.len() + 192);
        data.extend_from_slice(if done { DONE } else { GET });
        write::write_map_len(&mut data, 3)?;
        write::write_str(&mut data, "key")?;
        write::write_str(&mut data, &self.key)?;
        write::write_str(&mut data, "generation")?;
        match &self.generation {
            Some(g) => write::write_str(&mut data, g)?,
            None => write::write_nil(&mut data)?,
        }
        write::write_str(&mut data, "claim_id")?;
        write::write_str(&mut data, &self.claim_id)?;
        Ok(data)
    }

    pub fn decode(bytes: &[u8]) -> Option<(Self, bool)> {
        let (mut data, done) = if let Some(body) = bytes.strip_prefix(GET) {
            (body, false)
        } else {
            (bytes.strip_prefix(DONE)?, true)
        };
        if read::read_map_len(&mut data).ok()? != 3 {
            return None;
        }
        let (mut key, mut generation, mut claim_id) = (None, None, None);
        for _ in 0..3 {
            match text(&mut data, 16)? {
                "key" if key.is_none() => key = Some(text(&mut data, MAX_KEY)?.to_owned()),
                "claim_id" if claim_id.is_none() => {
                    claim_id = Some(text(&mut data, MAX_ID)?.to_owned())
                }
                "generation" if generation.is_none() => {
                    generation = Some(if data.first() == Some(&0xc0) {
                        data = &data[1..];
                        None
                    } else {
                        Some(text(&mut data, MAX_ID)?.to_owned())
                    });
                }
                _ => return None,
            }
        }
        if !data.is_empty() {
            return None;
        }
        Some((
            Self {
                key: key?,
                generation: generation?,
                claim_id: claim_id?,
            },
            done,
        ))
    }
}

pub(super) fn valid_key(key: &str) -> bool {
    !key.is_empty() && key.len() <= MAX_KEY
}

/// A GET without a claim ID discloses no addresses. Python answers
/// NOT_FOUND without acquiring a lease. Native peers distinguish absence
/// from that reply, so an ordinary miss never needs a wildcard claim.
#[derive(Debug, PartialEq, Eq)]
pub enum Discovery {
    Published(String),
    Absent,
    Legacy,
}

impl Discovery {
    pub fn request(key: &str) -> io::Result<Vec<u8>> {
        Self::probe(key, false)
    }

    pub fn sized_request(key: &str) -> io::Result<Vec<u8>> {
        Self::probe(key, true)
    }

    fn probe(key: &str, sized: bool) -> io::Result<Vec<u8>> {
        if !valid_key(key) {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let mut body = GET.to_vec();
        write::write_map_len(&mut body, if sized { 2 } else { 1 })?;
        write::write_str(&mut body, "key")?;
        write::write_str(&mut body, key)?;
        if sized {
            write::write_str(&mut body, "size")?;
            write::write_bool(&mut body, true)?;
        }
        Ok(body)
    }

    pub fn decode(reply: &[u8]) -> io::Result<Self> {
        if reply == NOT_FOUND {
            return Ok(Self::Legacy);
        }
        if let Some(id) = reply.strip_prefix(DISCOVERED) {
            if id.is_empty() {
                return Ok(Self::Absent);
            }
            if id.len() == 32 && id.iter().all(u8::is_ascii_hexdigit) {
                return Ok(Self::Published(String::from_utf8_lossy(id).into_owned()));
            }
        }
        Err(io::ErrorKind::InvalidData.into())
    }

    /// An optional eight-byte size is bound to the exact generation.
    /// Peers predating the probe can answer NOT_FOUND. In that case a
    /// client can repeat the original no-claim discovery request.
    pub fn decode_sized(reply: &[u8]) -> io::Result<(Self, Option<usize>)> {
        let split = DISCOVERED.len() + 32;
        if reply.len() == split + 8 {
            let bytes = u64::from_be_bytes(reply[split..].try_into().expect("eight bytes"));
            return Ok((
                Self::decode(&reply[..split])?,
                Some(usize::try_from(bytes).map_err(|_| io::ErrorKind::InvalidData)?),
            ));
        }
        Ok((Self::decode(reply)?, None))
    }

    pub(super) fn key(bytes: &[u8]) -> Option<(&str, bool)> {
        let mut data = bytes.strip_prefix(GET)?;
        let fields = read::read_map_len(&mut data).ok()?;
        if !matches!(fields, 1 | 2) || text(&mut data, 16)? != "key" {
            return None;
        }
        let key = text(&mut data, MAX_KEY)?;
        if fields == 2 && (text(&mut data, 16)? != "size" || !read::read_bool(&mut data).ok()?) {
            return None;
        }
        data.is_empty().then_some((key, fields == 2))
    }

    pub(super) fn reply(generation: Option<(&str, usize)>, sized: bool) -> Vec<u8> {
        let mut bytes = DISCOVERED.to_vec();
        if let Some((id, size)) = generation {
            bytes.extend_from_slice(id.as_bytes());
            if sized {
                bytes.extend_from_slice(&(size as u64).to_be_bytes());
            }
        }
        bytes
    }
}
