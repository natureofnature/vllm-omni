// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Internal receipts travel outside arbitrary model dictionaries. A marker
//! can detect lost control data, but cannot by itself authorize a route.
use super::*;
use serde::{Deserialize, Serialize};

const VERSION: u8 = 3;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct StageReceipt {
    version: u8,
    publication: String,
    request: String,
    from: u32,
    to: u32,
    key: String,
    pub fields: Vec<String>,
    pub delivery: Option<Delivery>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Delivery {
    size: usize,
    handle_digest: String,
    pub peer: Option<Peer>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Peer {
    pub host: String,
    pub port: u16,
    pub generation: String,
}

fn peer(raw: &Bound<'_, PyDict>) -> PyResult<Peer> {
    let meta = required(raw, "metadata")?.cast_into::<PyDict>()?;
    let host = required(&meta, "sender_host")?.extract::<String>()?;
    let port = settings::integer(&required(&meta, "sender_zmq_port")?)?;
    let generation = route::generation(&required(&meta, "generation")?)?;
    if !route::concrete(&host) || !(1..=65535).contains(&port) {
        return Err(invalid("invalid generated NIXL endpoint"));
    }
    if let Some(size) = meta.get_item("size")? {
        if size.extract::<usize>()? != required(raw, "size_bytes")?.extract::<usize>()? {
            return Err(invalid("NIXL receipt size disagreement"));
        }
    }
    Ok(Peer {
        host,
        port: port as u16,
        generation,
    })
}

// The v3 receipt adds publication identity to inline decisions. The
// provider key layout is unchanged, including its reserved v2 prefix.
const PREFIX: &str = "omni-stage-v2-";

fn compose(base: &str, publication: &str) -> PyResult<String> {
    if publication.len() != 32
        || !publication
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(invalid("invalid stage publication nonce"));
    }
    // The canonical key itself may already fill the legacy name limit.
    // Keep it in the receipt, never truncate it in the provider identity.
    Ok(format!(
        "{PREFIX}{:x}-{publication}",
        Sha256::digest(base.as_bytes())
    ))
}

pub(super) fn publication(base: &str) -> PyResult<(String, String)> {
    use std::io::Read;
    let mut nonce = [0u8; 16];
    std::fs::File::open("/dev/urandom")?.read_exact(&mut nonce)?;
    let id = format!("{:032x}", u128::from_ne_bytes(nonce));
    Ok((compose(base, &id)?, id))
}

pub(super) fn reserved(key: &str) -> bool {
    key.starts_with(PREFIX)
}

pub(super) fn marker(bytes: &Bound<'_, PyAny>) -> PyResult<String> {
    Ok(format!(
        "{:x}",
        Sha256::digest(bytes.cast::<PyBytes>()?.as_bytes())
    ))
}

impl StageTransfer {
    pub(super) fn issue<'py>(
        &self,
        py: Python<'py>,
        request: &str,
        key: &str,
        fields: Vec<String>,
        publication: String,
        handle: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let delivery = if let Some(raw) = handle {
            let needs_peer = self.owner.cfg.connector.as_deref() == Some("NixlConnector");
            Some(Delivery {
                size: required(raw, "size_bytes")?.extract()?,
                handle_digest: digest(raw)?,
                peer: needs_peer.then(|| peer(raw)).transpose()?,
            })
        } else {
            None
        };
        let receipt = StageReceipt {
            version: VERSION,
            publication,
            request: request.to_owned(),
            from: self.stage,
            to: self.target.ok_or_else(|| invalid("missing output edge"))?,
            key: key.to_owned(),
            fields,
            delivery,
        };
        let bytes = serde_json::to_vec(&receipt).map_err(|e| invalid(e.to_string()))?;
        Ok(PyBytes::new(py, &bytes))
    }

    pub(super) fn verify(
        &self,
        req: &Bound<'_, PyAny>,
        id: &str,
        prompt: &Bound<'_, PyDict>,
        handle: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Option<StageReceipt>> {
        let expected = match handle {
            Some(raw) => raw.get_item(MARKER)?,
            None => prompt.get_item(MARKER)?,
        };
        if handle.is_some() && prompt.contains(MARKER)? {
            return Err(invalid("two stage delivery dispositions"));
        }
        let raw = attr(req, "stage_payload_receipt")?;
        let (raw, expected) = match (raw, expected) {
            (None, None) => return Ok(None),
            (Some(raw), Some(mark)) => (raw, mark.extract::<String>()?),
            _ => return Err(invalid("missing native stage receipt or marker")),
        };
        if marker(&raw)? != expected {
            return Err(invalid("native stage receipt marker mismatch"));
        }
        let from = self
            .source
            .ok_or_else(|| invalid("missing incoming receipt source"))?;
        let record = self.verify_delivery(
            &raw,
            &wire_id(req, id)?,
            &key(req, id, from)?,
            from,
            self.stage,
            handle,
        )?;
        if record.delivery.is_none() {
            let tag = attr(req, "_stage_payload_tag")?
                .map(|v| v.extract::<String>())
                .transpose()?;
            if tag != Some(Self::_bind(id, &raw)?) {
                return Err(invalid("untrusted inline stage decision"));
            }
            for name in &record.fields {
                if prompt.get_item(name)?.is_none_or(|v| v.is_none()) {
                    return Err(invalid(format!("missing rejected inline field {name}")));
                }
            }
        }
        Ok(Some(record))
    }

    pub(super) fn verify_delivery(
        &self,
        raw: &Bound<'_, PyAny>,
        wire: &str,
        base: &str,
        from: u32,
        to: u32,
        handle: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<StageReceipt> {
        let record: StageReceipt = serde_json::from_slice(raw.cast::<PyBytes>()?.as_bytes())
            .map_err(|e| invalid(e.to_string()))?;
        if record.version != VERSION
            || record.request != wire
            || record.from != from
            || record.to != to
            || record.key != base
            || record.fields.is_empty()
        {
            return Err(invalid(
                "stage receipt does not match request and configured edge",
            ));
        }
        let key = compose(&record.key, &record.publication)?;
        match (&record.delivery, handle) {
            (Some(delivery), Some(handle)) => {
                if marker(raw)? != required(handle, MARKER)?.extract::<String>()? {
                    return Err(invalid("stage receipt and handle marker disagree"));
                }
                let clean = handle.copy()?;
                clean.del_item(MARKER)?;
                if validate_handle(&clean, &key, record.from, record.to)? != record.fields
                    || delivery.handle_digest != digest(&clean)?
                    || delivery.size != required(&clean, "size_bytes")?.extract::<usize>()?
                {
                    return Err(invalid("stage receipt and transfer handle disagree"));
                }
                if self.owner.cfg.connector.as_deref() == Some("NixlConnector") {
                    let peer = peer(&clean)?;
                    if !delivery.peer.as_ref().is_some_and(|p| {
                        p.host == peer.host
                            && p.port == peer.port
                            && p.generation == peer.generation
                    }) {
                        return Err(invalid("NIXL stage receipt and sender disagree"));
                    }
                } else if delivery.peer.is_some() {
                    return Err(invalid("NIXL receipt on another provider"));
                }
            }
            (None, None) => {}
            _ => return Err(invalid("changed stage disposition")),
        }
        Ok(record)
    }
}

/// Mint an inline-only decision. No provider can be consulted when an
/// optional field is absent from a caller-returned stage payload.
pub(super) fn inline<'py>(
    prompt: &Bound<'py, PyDict>,
    request: &str,
    source: u32,
    target: u32,
    fields: Vec<String>,
) -> PyResult<(Bound<'py, PyDict>, Option<Bound<'py, PyBytes>>)> {
    let key = route::opaque(format!("{request}_{source}_0"))?;
    let (_, publication) = publication(&key)?;
    let record = StageReceipt {
        version: VERSION,
        publication,
        request: request.to_string(),
        from: source,
        to: target,
        key,
        fields,
        delivery: None,
    };
    let bytes = serde_json::to_vec(&record).map_err(|e| invalid(e.to_string()))?;
    let receipt = PyBytes::new(prompt.py(), &bytes);
    let staged = prompt.copy()?;
    staged.set_item(MARKER, marker(&receipt)?)?;
    Ok((staged, Some(receipt)))
}
