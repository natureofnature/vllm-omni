// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! MessagePack subset used by the connector. No Python references cross this
//! boundary. The sender reserves binary ranges and the receiver borrows them.

use rmp::{decode as read, encode as write, Marker};
use std::io;

pub(super) const MAX_BYTES: usize = 1 << 30;
pub(super) const MAX_NODES: usize = 1 << 20;
pub(super) const MAX_DEPTH: usize = 64;

pub(super) enum Value<S, B> {
    Nil,
    Bool(bool),
    Int(i128),
    Float(f64),
    Text(S),
    Binary(B),
    List(Vec<Self>),
    Map(Vec<(Self, Self)>, usize),
}

pub(super) type Input = Value<String, usize>;
pub(super) type Output<'a> = Value<&'a str, &'a [u8]>;

#[derive(Default)]
pub(super) struct Frame {
    pub data: Vec<u8>,
    pub offsets: Vec<usize>,
}

impl Frame {
    pub fn pack(root: &Input, capacity: usize) -> io::Result<Self> {
        let mut frame = Self::default();
        frame
            .data
            .try_reserve_exact(capacity)
            .map_err(io::Error::other)?;
        frame.write(root)?;
        Ok(frame)
    }

    fn write(&mut self, node: &Input) -> io::Result<()> {
        let dst = &mut self.data;
        match node {
            Value::Nil => write::write_nil(dst)?,
            Value::Bool(b) => write::write_bool(dst, *b)?,
            Value::Int(i) if *i >= 0 => {
                write::write_uint(dst, *i as u64)?;
            }
            Value::Int(i) => {
                write::write_sint(dst, *i as i64)?;
            }
            Value::Float(f) => write::write_f64(dst, *f)?,
            Value::Text(s) => write::write_str(dst, s)?,
            Value::Binary(len) => {
                write::write_bin_len(dst, *len as u32)?;
                self.offsets.push(dst.len());
                dst.resize(dst.len() + len, 0);
            }
            Value::List(items) => {
                write::write_array_len(dst, items.len() as u32)?;
                for item in items {
                    self.write(item)?;
                }
            }
            Value::Map(items, declared) => {
                // The Python struct encoder reserves its header before
                // omitting defaults, so even a short map can be a Map16.
                if *declared > u16::MAX as usize {
                    dst.push(Marker::Map32.into());
                    dst.extend_from_slice(&(items.len() as u32).to_be_bytes());
                } else if *declared > 15 && items.len() <= 15 {
                    dst.push(Marker::Map16.into());
                    dst.extend_from_slice(&(items.len() as u16).to_be_bytes());
                } else {
                    write::write_map_len(dst, items.len() as u32)?;
                }
                for (k, v) in items {
                    self.write(k)?;
                    self.write(v)?;
                }
            }
        }
        Ok(())
    }
}

type Parsed<T> = Result<T, &'static str>;

pub(super) fn unpack(data: &[u8]) -> Parsed<Output<'_>> {
    if data.len() > MAX_BYTES {
        return Err("payload exceeds byte limit");
    }
    let mut reader = Reader {
        data,
        remaining: MAX_NODES - 1,
    };
    let root = reader.read(0)?;
    if !reader.data.is_empty() {
        return Err("trailing bytes after MessagePack payload");
    }
    Ok(root)
}

struct Reader<'a> {
    data: &'a [u8],
    remaining: usize,
}

const TRUNCATED: &str = "truncated MessagePack payload";

impl<'a> Reader<'a> {
    fn take(&mut self, len: u32) -> Parsed<&'a [u8]> {
        let (bytes, rest) = self.data.split_at_checked(len as usize).ok_or(TRUNCATED)?;
        self.data = rest;
        Ok(bytes)
    }

    // Charge all child slots up front, including siblings of any nested
    // container. A forged header must never drive an unbounded allocation.
    fn children(&mut self, count: usize) -> Parsed<()> {
        if count > self.remaining {
            return Err("payload exceeds node limit");
        }
        if count > self.data.len() {
            return Err(TRUNCATED);
        }
        self.remaining -= count;
        Ok(())
    }

    fn read(&mut self, depth: usize) -> Parsed<Output<'a>> {
        use Marker::*;
        if depth > MAX_DEPTH {
            return Err("payload exceeds nesting limit");
        }
        let input = &mut self.data;
        let marker = Marker::from_u8(*input.first().ok_or(TRUNCATED)?);
        Ok(match marker {
            Null => {
                read::read_nil(input).map_err(|_| TRUNCATED)?;
                Value::Nil
            }
            True | False => Value::Bool(read::read_bool(input).map_err(|_| TRUNCATED)?),
            FixPos(_) | FixNeg(_) | U8 | U16 | U32 | U64 | I8 | I16 | I32 | I64 => {
                Value::Int(read::read_int(input).map_err(|_| TRUNCATED)?)
            }
            F32 => Value::Float(read::read_f32(input).map_err(|_| TRUNCATED)? as f64),
            F64 => Value::Float(read::read_f64(input).map_err(|_| TRUNCATED)?),
            FixStr(_) | Str8 | Str16 | Str32 => {
                let n = read::read_str_len(input).map_err(|_| TRUNCATED)?;
                Value::Text(std::str::from_utf8(self.take(n)?).map_err(|_| "invalid UTF-8")?)
            }
            Bin8 | Bin16 | Bin32 => {
                let n = read::read_bin_len(input).map_err(|_| TRUNCATED)?;
                Value::Binary(self.take(n)?)
            }
            FixArray(_) | Array16 | Array32 => {
                let n = read::read_array_len(input).map_err(|_| TRUNCATED)? as usize;
                self.children(n)?;
                let mut items = Vec::with_capacity(n);
                for _ in 0..n {
                    items.push(self.read(depth + 1)?);
                }
                Value::List(items)
            }
            FixMap(_) | Map16 | Map32 => {
                let n = read::read_map_len(input).map_err(|_| TRUNCATED)? as usize;
                self.children(n.checked_mul(2).ok_or("map length overflow")?)?;
                let mut fields = Vec::with_capacity(n);
                for _ in 0..n {
                    fields.push((self.read(depth + 1)?, self.read(depth + 1)?));
                }
                Value::Map(fields, n)
            }
            _ => return Err("unsupported MessagePack marker"),
        })
    }
}
