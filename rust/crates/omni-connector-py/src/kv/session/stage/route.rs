// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Binding and validation of explicit stage receipts. Internal producers
//! may choose opaque keys and override either stage. The configured endpoint
//! remains authoritative for the provider and deployment.
use super::*;
use pyo3::types::PyBool;

pub(super) struct Descriptor {
    pub digest: String,
    pub fields: Option<Vec<String>>,
    pub size: Option<usize>,
}

pub(super) struct Route<'py> {
    pub key: String,
    pub from: String,
    pub to: String,
    pub metadata: Option<Bound<'py, PyDict>>,
    pub explicit: Option<Descriptor>,
}

pub(super) fn opaque(text: String) -> PyResult<String> {
    if text.is_empty()
        || text.len() > 255
        || text == "."
        || text.contains("..")
        || text.contains(['/', '\\', '\0'])
        || text.chars().any(char::is_control)
    {
        return Err(invalid("invalid diffusion stage handle key or stage"));
    }
    Ok(text)
}

fn stage(raw: &Bound<'_, PyDict>, name: &str, default: Option<u32>) -> PyResult<String> {
    match raw.get_item(name)? {
        Some(v) if v.is_instance_of::<PyString>() => opaque(v.extract()?),
        Some(v) => Ok(settings::integer(&v)?.to_string()),
        None => default
            .map(|s| s.to_string())
            .ok_or_else(|| invalid("missing incoming diffusion edge")),
    }
}

fn pair(dict: &Bound<'_, PyDict>, host_key: &str, port_key: &str) -> PyResult<Option<Address>> {
    let host = dict.get_item(host_key)?.filter(|v| !v.is_none());
    let port = dict.get_item(port_key)?.filter(|v| !v.is_none());
    let (host, port) = match (host, port) {
        (None, None) => return Ok(None),
        (Some(host), Some(port)) => (host.extract::<String>()?, settings::integer(&port)?),
        _ => return Err(invalid("incomplete diffusion sender endpoint")),
    };
    if !concrete(&host) || !(1..=65535).contains(&port) {
        return Err(invalid("invalid diffusion sender endpoint"));
    }
    Ok(Some(Address {
        host,
        port: port as u16,
    }))
}

fn discovery(host: &str) -> bool {
    host.eq_ignore_ascii_case("auto") || matches!(host, "" | "0.0.0.0" | "::" | "*")
}

pub(super) fn concrete(host: &str) -> bool {
    host == host.trim() && !discovery(host)
}

pub(super) fn configured_peer(config: &Bound<'_, PyAny>) -> PyResult<Option<Address>> {
    let Some(kv) = attr(config, "omni_kv_config")? else {
        return Ok(None);
    };
    let Some(spec) = kv
        .cast::<PyDict>()?
        .get_item("connector_config")?
        .filter(|v| !v.is_none())
    else {
        return Ok(None);
    };
    configured_sender(spec.cast::<PyDict>()?)
}

pub(in crate::kv::session) fn configured_sender(
    spec: &Bound<'_, PyDict>,
) -> PyResult<Option<Address>> {
    if let Some(name) = spec.get_item("sender_host")?.filter(|name| !name.is_none()) {
        let host = name.extract::<String>()?;
        if discovery(&host) {
            // Discovery placeholders do not authorize a prompt-supplied
            // endpoint. A generated receipt supplies the actual address.
            if let Some(port) = spec.get_item("sender_zmq_port")?.filter(|v| !v.is_none()) {
                if !(1..=65535).contains(&settings::integer(&port)?) {
                    return Err(invalid("invalid configured diffusion sender port"));
                }
            }
            return Ok(None);
        }
    }
    pair(spec, "sender_host", "sender_zmq_port")
}

fn sender(req: &Bound<'_, PyAny>, from: &str) -> PyResult<Option<Address>> {
    for name in ["payload_sender_info", "kv_sender_info"] {
        if let Some(raw) = attr(req, name)? {
            let info = raw.cast::<PyDict>()?;
            let numeric = from.parse::<u32>().ok();
            if numeric.is_none() {
                if let Some(peer) = info.get_item(from)? {
                    return Address::resolve(Some(peer.cast::<PyDict>()?), None);
                }
            }
            if let Some(addr) = Address::resolve(Some(info), numeric)? {
                return Ok(Some(addr));
            }
        }
    }
    Ok(None)
}

pub(super) fn generation(value: &Bound<'_, PyAny>) -> PyResult<String> {
    let id = value.extract::<String>()?;
    if id.len() != 32 || !id.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(invalid("invalid stage receipt generation"));
    }
    Ok(id)
}

impl StageTransfer {
    pub(super) fn route<'py>(
        &self,
        req: &Bound<'py, PyAny>,
        id: &str,
        handle: Option<&Bound<'py, PyDict>>,
        trusted: Option<&receipt::StageReceipt>,
    ) -> PyResult<Route<'py>> {
        let Some(raw) = handle else {
            let from = self
                .source
                .filter(|source| *source != self.stage)
                .ok_or_else(|| invalid("missing incoming diffusion edge"))?;
            let from_text = from.to_string();
            return Ok(Route {
                key: key(req, id, from)?,
                from: from_text.clone(),
                to: self.stage.to_string(),
                metadata: if trusted.is_some() {
                    None
                } else {
                    sender(req, &from_text)?
                        .map(|a| a.metadata(req.py(), 0))
                        .transpose()?
                },
                explicit: None,
            });
        };
        let tag = attr(req, "_stage_payload_tag")?
            .map(|v| v.extract::<String>())
            .transpose()?;
        let expected = Self::_bind(id, raw)?;
        if tag.as_ref() != Some(&expected) {
            return Err(invalid("untrusted or changed diffusion stage handle"));
        }
        let key = opaque(required(raw, "key")?.extract()?)?;
        if trusted.is_none() && receipt::reserved(&key) {
            return Err(invalid(
                "private stage handle requires a native delivery receipt",
            ));
        }
        let from = stage(raw, "from_stage", self.source)?;
        let to = stage(raw, "to_stage", Some(self.stage))?;
        let size = raw
            .get_item("size_bytes")?
            .map(|v| {
                if v.is_instance_of::<PyBool>() {
                    return Err(invalid("invalid stage receipt size"));
                }
                let size = v.extract::<usize>()?;
                if !(1..=codec::MAX_FRAME_BYTES).contains(&size) {
                    return Err(invalid("invalid stage receipt size"));
                }
                Ok(size)
            })
            .transpose()?;
        let fields = raw
            .get_item("payload_keys")?
            .map(|v| names(&v))
            .transpose()?;
        if fields.as_ref().is_some_and(Vec::is_empty) {
            return Err(invalid("empty diffusion handle field list"));
        }
        let mut metadata = raw
            .get_item("metadata")?
            .filter(|v| !v.is_none())
            .map(|v| v.cast_into::<PyDict>())
            .transpose()?
            .filter(|d| !d.is_empty());
        let mut pinned = raw
            .get_item("generation")?
            .map(|v| generation(&v))
            .transpose()?;
        let mut supplied = false;
        if let Some(meta) = &metadata {
            if let Some(value) = meta.get_item("generation")? {
                let embedded = generation(&value)?;
                if pinned.as_ref().is_some_and(|pin| pin != &embedded) {
                    return Err(invalid("conflicting stage generations"));
                }
                pinned = Some(embedded);
            }
            for (name, port) in [
                ("source_host", "source_port"),
                ("sender_host", "sender_zmq_port"),
            ] {
                if let Some(address) = pair(meta, name, port)? {
                    let matches =
                        |peer: &Address| peer.host == address.host && peer.port == address.port;
                    let provided = sender(req, &from)?;
                    let generated = trusted
                        .and_then(|r| r.delivery.as_ref())
                        .and_then(|d| d.peer.as_ref());
                    if self.peer.as_ref().is_some_and(|p| !matches(p))
                        || provided.as_ref().is_some_and(|p| !matches(p))
                        || generated
                            .is_some_and(|p| p.host != address.host || p.port != address.port)
                        || (self.peer.is_none() && provided.is_none() && generated.is_none())
                    {
                        return Err(invalid("stage handle names an unconfigured sender"));
                    }
                    supplied = true;
                }
            }
        }
        if pinned.is_some()
            && self.owner.cfg.connector.as_deref() != Some("NixlConnector")
            && !self.owner.cfg.paired()
        {
            return Err(invalid("provider cannot validate this stage generation"));
        }
        if metadata.is_none() || (pinned.is_some() && !supplied) {
            if let Some(peer) = sender(req, &from)? {
                let route = peer.metadata(req.py(), 0)?;
                if let Some(old) = metadata {
                    route.update(old.as_mapping())?;
                }
                metadata = Some(route);
            }
        }
        if let Some(pin) = pinned {
            let copy = metadata
                .map(|m| m.copy())
                .transpose()?
                .unwrap_or_else(|| PyDict::new(req.py()));
            copy.set_item("generation", pin)?;
            metadata = Some(copy)
        }
        Ok(Route {
            key,
            from,
            to,
            metadata,
            explicit: Some(Descriptor {
                digest: expected,
                fields,
                size,
            }),
        })
    }
}
