// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! One validated reply template per registration. No structural parsing or
//! size checks remain once the lease has been granted to a reader.

use super::wire::{text, MAX_ID, MAX_METADATA};
use rmp::{decode as read, encode as write, Marker};
use std::collections::HashSet;

const MAX_FIELDS: u32 = 64;

pub(super) struct Metadata(Vec<u8>);

impl Metadata {
    pub fn prepare(encoded: &[u8], generation: &str) -> Option<Self> {
        if encoded.len() > MAX_METADATA - 256 {
            return None;
        }
        let mut body = encoded;
        let count = read::read_map_len(&mut body).ok()?;
        if count == 0 || count > MAX_FIELDS {
            return None;
        }
        let mut cursor = body;
        let mut fields = HashSet::new();
        for _ in 0..count {
            let field = text(&mut cursor, 64)?;
            if !fields.insert(field) || field == "claim_id" {
                return None;
            }
            if field == "generation" {
                if text(&mut cursor, MAX_ID)? != generation {
                    return None;
                }
            } else {
                value(&mut cursor, 0)?;
            }
        }
        if !cursor.is_empty() || !fields.contains("generation") {
            return None;
        }
        let mut template = Vec::with_capacity(body.len() + 16);
        write::write_map_len(&mut template, count + 1).ok()?;
        template.extend_from_slice(body);
        write::write_str(&mut template, "claim_id").ok()?;
        Some(Self(template))
    }

    pub fn reply(&self, id: &str) -> Vec<u8> {
        let mut data = Vec::with_capacity(self.0.len() + id.len() + 5);
        data.extend_from_slice(&self.0);
        write::write_str(&mut data, id).expect("writing a bounded claim identifier to a Vec");
        data
    }
}

// Walk the limited MessagePack subset used for NIXL descriptors. Reject
// extension and reserved markers, truncated payloads and excessive nesting.
fn value(data: &mut &[u8], depth: usize) -> Option<()> {
    if depth > 16 {
        return None;
    }
    let bytes = match Marker::from_u8(*data.first()?) {
        Marker::FixPos(_) | Marker::FixNeg(_) | Marker::Null | Marker::True | Marker::False => 1,
        Marker::U8 | Marker::I8 => 2,
        Marker::U16 | Marker::I16 => 3,
        Marker::U32 | Marker::I32 | Marker::F32 => 5,
        Marker::U64 | Marker::I64 | Marker::F64 => 9,
        Marker::Bin8 | Marker::Bin16 | Marker::Bin32 => read::read_bin_len(data).ok()? as usize,
        Marker::FixStr(_) | Marker::Str8 | Marker::Str16 | Marker::Str32 => {
            let n = read::read_str_len(data).ok()? as usize;
            std::str::from_utf8(data.get(..n)?).ok()?;
            n
        }
        Marker::FixArray(_) | Marker::Array16 | Marker::Array32 => {
            let n = read::read_array_len(data).ok()? as usize;
            if n > data.len() {
                return None;
            }
            for _ in 0..n {
                value(data, depth + 1)?;
            }
            return Some(());
        }
        Marker::FixMap(_) | Marker::Map16 | Marker::Map32 => {
            let n = read::read_map_len(data).ok()?;
            if n > MAX_FIELDS {
                return None;
            }
            let mut keys = HashSet::new();
            for _ in 0..n {
                if !keys.insert(text(data, 64)?) {
                    return None;
                }
                value(data, depth + 1)?;
            }
            return Some(());
        }
        _ => return None,
    };
    *data = data.get(bytes..)?;
    Some(())
}
