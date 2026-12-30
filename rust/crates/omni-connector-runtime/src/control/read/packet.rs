// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Length-bounded read requests and opaque SDK registration descriptors.
use crate::control::{
    identifier,
    transfer::{GUARD, PAGE},
    wire::{text, valid_key, MAX_KEY},
};
use rmp::{decode as read, encode as write};
use std::io;

pub(super) const HELLO: u8 = 1;
pub(super) const QUERY: u8 = 2;
pub(super) const CLAIM: u8 = 3;
pub(super) const RELEASE: u8 = 4;
pub(super) const EMPTY: u8 = 5;
pub(super) const OFFER: u8 = 6;
pub(super) const REGION: u8 = 7;
pub(super) const ACK: u8 = 8;
pub(super) const CLOSED: u8 = 9;
pub(super) const REJECTED: u8 = 10;
const DESCRIPTOR_LIMIT: usize = 128 * 1024;

pub(super) fn malformed() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "invalid native READ frame or region",
    )
}

fn id(data: &mut &[u8]) -> Option<String> {
    let value = text(data, 32)?;
    (value.len() == 32 && value.bytes().all(|b| b.is_ascii_hexdigit())).then(|| value.to_owned())
}

fn bin<'a>(data: &mut &'a [u8], limit: usize) -> Option<&'a [u8]> {
    let n = read::read_bin_len(data).ok()? as usize;
    if n == 0 || n > limit || n > data.len() {
        return None;
    }
    let (bytes, rest) = data.split_at(n);
    *data = rest;
    Some(bytes)
}

fn number(data: &mut &[u8]) -> Option<usize> {
    let size: u64 = read::read_int(data).ok()?;
    usize::try_from(size).ok()
}

#[derive(Clone, PartialEq, Eq)]
pub struct Offer {
    pub key: String,
    pub producer: String,
    pub generation: String,
    pub size: usize,
    pub raw: bool,
    pub digest: [u8; 32],
}

impl Offer {
    fn encode(&self, out: &mut Vec<u8>) -> io::Result<()> {
        write::write_str(out, &self.key)?;
        write::write_str(out, &self.producer)?;
        write::write_str(out, &self.generation)?;
        write::write_uint(out, self.size as u64)?;
        write::write_bool(out, self.raw)?;
        write::write_bin(out, &self.digest)?;
        Ok(())
    }

    fn read(input: &mut &[u8]) -> Option<Self> {
        let key = text(input, MAX_KEY)?.to_owned();
        let producer = id(input)?;
        let generation = id(input)?;
        let size = number(input)?;
        let raw = read::read_bool(input).ok()?;
        let digest = bin(input, 32)?.try_into().ok()?;
        (size > 0).then_some(Self {
            key,
            producer,
            generation,
            size,
            raw,
            digest,
        })
    }

    pub(super) fn answer(&self) -> io::Result<Vec<u8>> {
        let mut out = vec![OFFER];
        self.encode(&mut out)?;
        Ok(out)
    }

    pub(super) fn discover(mut data: &[u8], key: &str, producer: &str) -> io::Result<Option<Self>> {
        if data == [EMPTY] {
            return Ok(None);
        }
        data = data.strip_prefix(&[OFFER]).ok_or_else(malformed)?;
        let offer = Self::read(&mut data).ok_or_else(malformed)?;
        if !data.is_empty() || offer.key != key || offer.producer != producer {
            return Err(malformed());
        }
        Ok(Some(offer))
    }
}

#[derive(Clone, PartialEq, Eq)]
pub struct Claim {
    pub offer: Offer,
    pub(super) receiver: String,
    pub(super) id: String,
}

impl Claim {
    pub(super) fn new(offer: Offer, receiver: &str) -> io::Result<Self> {
        Ok(Self {
            offer,
            receiver: receiver.to_owned(),
            id: identifier()?,
        })
    }

    pub(super) fn request(&self, kind: u8) -> io::Result<Vec<u8>> {
        let mut out = vec![kind];
        self.offer.encode(&mut out)?;
        write::write_str(&mut out, &self.receiver)?;
        write::write_str(&mut out, &self.id)?;
        Ok(out)
    }

    pub(super) fn parse(mut data: &[u8]) -> Option<Self> {
        let offer = Offer::read(&mut data)?;
        let receiver = id(&mut data)?;
        let id = id(&mut data)?;
        data.is_empty().then_some(Self {
            offer,
            receiver,
            id,
        })
    }
}

pub(super) fn query(key: &str, producer: &str) -> io::Result<Vec<u8>> {
    if !valid_key(key) {
        return Err(malformed());
    }
    let mut out = vec![QUERY];
    write::write_str(&mut out, producer)?;
    write::write_str(&mut out, key)?;
    Ok(out)
}

pub(super) fn key<'a>(mut bytes: &'a [u8], producer: &str) -> Option<&'a str> {
    if id(&mut bytes)? != producer {
        return None;
    }
    let name = text(&mut bytes, MAX_KEY)?;
    bytes.is_empty().then_some(name)
}

pub(super) fn hello(producer: &str) -> io::Result<Vec<u8>> {
    let mut out = vec![HELLO];
    write::write_str(&mut out, producer)?;
    Ok(out)
}

pub(super) fn parse_hello(data: &[u8]) -> Option<String> {
    let mut bytes = data.strip_prefix(&[HELLO])?;
    let producer = id(&mut bytes)?;
    bytes.is_empty().then_some(producer)
}

#[derive(Clone, PartialEq, Eq)]
pub enum Descriptor {
    Yuanrong { rpc_port: u16, base: usize },
    Mori { engine: Vec<u8>, memory: Vec<u8> },
}

#[derive(Clone, PartialEq, Eq)]
pub struct Registration {
    pub capacity: usize,
    pub descriptor: Descriptor,
}

impl Registration {
    pub fn validate(&self) -> io::Result<()> {
        if self.capacity < 2 * PAGE
            || !self.capacity.is_multiple_of(PAGE)
            || self.capacity > isize::MAX as usize
        {
            return Err(malformed());
        }
        match &self.descriptor {
            Descriptor::Yuanrong { rpc_port, base } => {
                if *rpc_port == 0
                    || *base == 0
                    || !base.is_multiple_of(PAGE)
                    || base.checked_add(self.capacity).is_none()
                {
                    return Err(malformed());
                }
            }
            Descriptor::Mori { engine, memory } => {
                for part in [engine, memory] {
                    if part.is_empty() || part.len() > DESCRIPTOR_LIMIT {
                        return Err(malformed());
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn region(&self, offset: usize) -> io::Result<Vec<u8>> {
        let mut out = vec![REGION];
        write::write_uint(&mut out, self.capacity as u64)?;
        write::write_uint(&mut out, offset as u64)?;
        match &self.descriptor {
            Descriptor::Yuanrong { rpc_port, base } => {
                out.push(1);
                write::write_uint(&mut out, *rpc_port as u64)?;
                write::write_uint(&mut out, *base as u64)?;
            }
            Descriptor::Mori { engine, memory } => {
                out.push(2);
                write::write_bin(&mut out, engine)?;
                write::write_bin(&mut out, memory)?;
            }
        }
        Ok(out)
    }
}

/// The authenticated reply binds this range to the precise claim,
/// including issuer, receiver, bytes, digest and both generations.
pub struct Region {
    pub registration: Registration,
    pub offset: usize,
}

impl Region {
    pub(super) fn decode(data: &[u8], size: usize) -> io::Result<Self> {
        let mut input = data.strip_prefix(&[REGION]).ok_or_else(malformed)?;
        let capacity = number(&mut input).ok_or_else(malformed)?;
        let offset = number(&mut input).ok_or_else(malformed)?;
        if size == 0
            || offset < PAGE
            || !offset.is_multiple_of(PAGE)
            || offset
                .checked_add(size)
                .and_then(|end| end.checked_add(GUARD))
                .is_none_or(|end| end > capacity)
        {
            return Err(malformed());
        }
        let descriptor = match input.split_first() {
            Some((1, mut tail)) => {
                let rpc_port = number(&mut tail)
                    .and_then(|v| u16::try_from(v).ok())
                    .ok_or_else(malformed)?;
                let base = number(&mut tail).ok_or_else(malformed)?;
                if !tail.is_empty() {
                    return Err(malformed());
                }
                Descriptor::Yuanrong { rpc_port, base }
            }
            Some((2, mut tail)) => {
                let engine = bin(&mut tail, DESCRIPTOR_LIMIT)
                    .ok_or_else(malformed)?
                    .to_vec();
                let memory = bin(&mut tail, DESCRIPTOR_LIMIT)
                    .ok_or_else(malformed)?
                    .to_vec();
                if !tail.is_empty() {
                    return Err(malformed());
                }
                Descriptor::Mori { engine, memory }
            }
            _ => return Err(malformed()),
        };
        let registration = Registration {
            capacity,
            descriptor,
        };
        registration.validate()?;
        Ok(Self {
            registration,
            offset,
        })
    }
}
