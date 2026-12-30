// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Public discovery is a read-only Python-compatible query. No
//! registration address appears in a query, receipt, or pull. Only a
//! matching live operation can return a region on the paired channel.

use super::{GUARD, PAGE};
use crate::control::{
    identifier,
    wire::{text, valid_key, MAX_KEY},
};
use rmp::{decode as read, encode as write};
use std::io;
use std::time::Duration;

pub(super) const ERROR: &[u8] = b"trans_error";
pub(super) const MISSING: &[u8] = b"info_not_found";
const QUERY: &[u8] = b"query_info";
// The reserved MessagePack byte makes these invalid legacy pull requests.
const NATIVE: &[u8] = b"\xc1OMNI\x01";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Protocol {
    MooncakeTcpV2,
}

impl Protocol {
    pub fn sdk_sha256(self) -> &'static str {
        match self {
            Self::MooncakeTcpV2 => {
                "8921c3cf08dec4585405a476edfd81c2a677005889395c2e3090fc6860a7a044"
            }
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::MooncakeTcpV2 => "omni.mooncake.cpu.tcp.0.3.14",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Offer {
    pub key: String,
    pub producer: String,
    pub generation: String,
    pub size: usize,
    pub raw: bool,
    pub protocol: Protocol,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Operation {
    pub offer: Offer,
    pub receiver: String,
    pub id: String,
}

fn id(input: &mut &[u8]) -> Option<String> {
    let value = text(input, 32)?;
    (value.len() == 32 && value.bytes().all(|b| b.is_ascii_hexdigit())).then(|| value.to_owned())
}

impl Offer {
    pub fn query(key: &str) -> io::Result<Vec<u8>> {
        if !valid_key(key) {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let mut out = QUERY.to_vec();
        write::write_map_len(&mut out, 1)?;
        write::write_str(&mut out, "request_id")?;
        write::write_str(&mut out, key)?;
        Ok(out)
    }

    pub(super) fn parse_query(data: &[u8]) -> Option<&str> {
        let mut input = data.strip_prefix(QUERY)?;
        if read::read_map_len(&mut input).ok()? != 1 || text(&mut input, 16)? != "request_id" {
            return None;
        }
        let key = text(&mut input, MAX_KEY)?;
        input.is_empty().then_some(key)
    }

    fn encode(&self, out: &mut Vec<u8>) -> io::Result<()> {
        write::write_map_len(out, 7)?;
        for (key, value) in [
            ("request_id", self.key.as_str()),
            ("native_protocol", self.protocol.name()),
            ("sdk_sha256", self.protocol.sdk_sha256()),
            ("producer_incarnation", &self.producer),
            ("generation", &self.generation),
        ] {
            write::write_str(out, key)?;
            write::write_str(out, value)?;
        }
        write::write_str(out, "is_fast_path")?;
        write::write_bool(out, self.raw)?;
        write::write_str(out, "data_size")?;
        write::write_uint(out, self.size as u64)?;
        Ok(())
    }

    pub(super) fn reply(&self) -> io::Result<Vec<u8>> {
        let mut data = Vec::new();
        self.encode(&mut data)?;
        Ok(data)
    }

    fn read(input: &mut &[u8]) -> Option<Self> {
        if read::read_map_len(input).ok()? != 7 {
            return None;
        }
        let (mut key, mut producer, mut generation, mut protocol, mut raw, mut size) =
            (None, None, None, None, None, None);
        let mut sdk = None;
        for _ in 0..7 {
            match text(input, 32)? {
                "request_id" => key = Some(text(input, MAX_KEY)?.to_owned()),
                "sdk_sha256" => sdk = Some(text(input, 64)?),
                "native_protocol" => {
                    protocol = match text(input, 64)? {
                        "omni.mooncake.cpu.tcp.0.3.14" => Some(Protocol::MooncakeTcpV2),
                        _ => return None,
                    }
                }
                "producer_incarnation" => producer = Some(id(input)?),
                "generation" => generation = Some(id(input)?),
                "data_size" => {
                    size = Some(usize::try_from(read::read_int::<u64, _>(input).ok()?).ok()?)
                }
                "is_fast_path" => raw = Some(read::read_bool(input).ok()?),
                _ => return None,
            }
        }
        let size = size?;
        if size == 0 || size > isize::MAX as usize || protocol?.sdk_sha256() != sdk? {
            return None;
        }
        Some(Self {
            key: key?,
            producer: producer?,
            generation: generation?,
            protocol: protocol?,
            size,
            raw: raw?,
        })
    }

    pub fn discover(key: &str, protocol: Protocol, reply: &[u8]) -> io::Result<Option<Self>> {
        if reply == MISSING {
            return Ok(None);
        }
        let mut input = reply;
        Self::read(&mut input)
            .filter(|offer| input.is_empty() && offer.key == key && offer.protocol == protocol)
            .map(Some)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "missing or incompatible native transfer capability",
                )
            })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Request {
    Pull = 1,
    Poll = 2,
    Fence = 3,
    Region = 4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Status {
    Pending = 10,
    Complete([u8; 32]) = 11,
    Never = 12,
    Uncertain = 13,
    Unknown = 14,
}

impl Operation {
    pub fn new(offer: Offer, receiver: &str) -> io::Result<Self> {
        Ok(Self {
            offer,
            receiver: receiver.to_owned(),
            id: identifier()?,
        })
    }

    fn frame(&self, kind: u8) -> io::Result<Vec<u8>> {
        let mut out = NATIVE.to_vec();
        out.push(kind);
        self.offer.encode(&mut out)?;
        write::write_str(&mut out, &self.receiver)?;
        write::write_str(&mut out, &self.id)?;
        Ok(out)
    }

    fn read(input: &mut &[u8]) -> Option<(Self, u8)> {
        let (&kind, rest) = input.strip_prefix(NATIVE)?.split_first()?;
        *input = rest;
        Some((
            Self {
                offer: Offer::read(input)?,
                receiver: id(input)?,
                id: id(input)?,
            },
            kind,
        ))
    }

    pub fn request(&self, kind: Request) -> io::Result<Vec<u8>> {
        self.frame(kind as u8)
    }

    pub(super) fn decode(mut input: &[u8]) -> Option<(Self, Request)> {
        let (op, kind) = Self::read(&mut input)?;
        if !input.is_empty() {
            return None;
        }
        let kind = match kind {
            1 => Request::Pull,
            2 => Request::Poll,
            3 => Request::Fence,
            4 => Request::Region,
            _ => return None,
        };
        Some((op, kind))
    }

    pub(super) fn reply(&self, status: Status) -> io::Result<Vec<u8>> {
        match status {
            Status::Complete(digest) => {
                let mut frame = self.frame(11)?;
                frame.extend_from_slice(&digest);
                Ok(frame)
            }
            Status::Pending => self.frame(10),
            Status::Never => self.frame(12),
            Status::Uncertain => self.frame(13),
            Status::Unknown => self.frame(14),
        }
    }

    pub fn status(&self, mut input: &[u8]) -> Option<Status> {
        let (op, kind) = Self::read(&mut input)?;
        if (!input.is_empty() && kind != 11) || self != &op {
            return None;
        }
        Some(match kind {
            10 => Status::Pending,
            11 => Status::Complete(input.try_into().ok()?),
            12 => Status::Never,
            13 => Status::Uncertain,
            14 => Status::Unknown,
            _ => return None,
        })
    }
}

/// Private, one-shot registration descriptor. Host and control identities
/// are configured by the endpoint, never selected from a packet.
#[derive(Clone, Copy)]
pub struct Region {
    pub port: u16,
    pub budget: Duration,
    base: u64,
    pool: usize,
    offset: usize,
    len: usize,
}

impl Region {
    pub fn new(port: u16, base: u64, pool: usize, offset: usize, len: usize) -> Option<Self> {
        let end = offset.checked_add(len)?.checked_add(GUARD)?;
        base.checked_add(pool as u64)?;
        if port == 0
            || base == 0
            || !base.is_multiple_of(PAGE as u64)
            || !pool.is_multiple_of(PAGE)
            || pool > isize::MAX as usize
            || offset < PAGE
            || !offset.is_multiple_of(PAGE)
            || len == 0
            || end > pool
        {
            return None;
        }
        Some(Self {
            port,
            budget: Duration::ZERO,
            base,
            pool,
            offset,
            len,
        })
    }

    pub fn address(&self) -> u64 {
        self.base + self.offset as u64
    }

    pub(super) fn reply(&self, op: &Operation, remaining: Duration) -> io::Result<Vec<u8>> {
        if self.len != op.offer.size {
            return Err(io::ErrorKind::InvalidData.into());
        }
        let mut out = op.frame(20)?;
        for value in [
            u64::from(self.port),
            self.base,
            self.pool as u64,
            self.offset as u64,
            self.len as u64,
            u64::try_from(remaining.as_nanos()).unwrap_or(u64::MAX),
        ] {
            write::write_uint(&mut out, value)?;
        }
        Ok(out)
    }

    pub fn decode(op: &Operation, mut input: &[u8]) -> Option<Self> {
        let (expected, kind) = Operation::read(&mut input)?;
        if &expected != op || kind != 20 {
            return None;
        }
        let mut number = || read::read_int::<u64, _>(&mut input).ok();
        let port = u16::try_from(number()?).ok()?;
        let base = number()?;
        let pool = usize::try_from(number()?).ok()?;
        let offset = usize::try_from(number()?).ok()?;
        let len = usize::try_from(number()?).ok()?;
        let budget = Duration::from_nanos(number()?);
        if len != op.offer.size || !input.is_empty() {
            return None;
        }
        let mut region = Self::new(port, base, pool, offset, len)?;
        region.budget = budget;
        Some(region)
    }
}
