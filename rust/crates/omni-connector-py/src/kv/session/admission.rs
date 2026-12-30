// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! The orchestrator passes exact producer admissions over its internal
//! request channel. Neither request metadata nor global_request_id supplies
//! the storage generation. Unbound sessions retain the direct KV API.
use super::*;
use crate::policy::RequestEdge;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

type Stream = (String, String);
type Contact = (String, u16);

pub(super) struct Binding {
    pub edge: String,
    pub identity: String,
    per_sample: bool,
    pub collector: bool,
    provider: Provider,
}

enum Provider {
    Shm,
    Nixl,
    Paired,
    Store(Box<store::Link>),
}

fn mismatch() -> PyErr {
    invalid("invalid or missing native KV admission")
}

fn hex(value: &str, len: usize) -> bool {
    value.len() == len
        && value
            .bytes()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
}

pub(super) fn valid_stream(owner: &str, stream: &str, collector: bool) -> bool {
    let (id, suffix) = stream.split_at_checked(32).unwrap_or(("", ""));
    !owner.is_empty()
        && hex(id, 32)
        && id.as_bytes()[12] == b'4'
        && matches!(id.as_bytes()[16], b'8' | b'9' | b'a' | b'b')
        && (suffix.is_empty()
            || (collector
                && matches!(suffix, "__cfg_text" | "__cfg_img")
                && owner.ends_with(suffix)))
}

impl Binding {
    pub fn store(&self) -> Option<&store::Link> {
        match &self.provider {
            Provider::Store(link) => Some(link),
            _ => None,
        }
    }

    pub fn new(
        py: Python<'_>,
        edge: &RequestEdge,
        cfg: &Settings,
        endpoint: &NativeEndpoint,
        per_sample: bool,
        config: &Bound<'_, PyDict>,
    ) -> PyResult<Self> {
        let (source_tp, target_tp, _) = cfg.topo.sizes();
        let expected = if cfg.send { "sender" } else { "receiver" };
        if !edge.cache
            || cfg.send == cfg.recv
            || cfg.source != Some(0)
            || cfg.target != Some(1)
            || cfg.stage != Some(cfg.recv as u32)
            || cfg.collector != (cfg.recv && edge.collector.is_some())
            || per_sample != (cfg.send && edge.per_sample)
            || cfg.role.as_deref() != Some(expected)
            || source_tp != edge.source_tp
            || target_tp != edge.target_tp
            || cfg.connector.as_deref() != Some(endpoint.provider_name())
        {
            return Err(mismatch());
        }
        let scope = cfg
            .scope
            .as_deref()
            .filter(|s| !s.is_empty())
            .ok_or_else(mismatch)?;
        let identity = endpoint
            .payload_identity(py, (0, 1), cfg.recv as u32, scope)?
            .ok_or_else(mismatch)?;
        let provider = match endpoint.provider_name() {
            "SharedMemoryConnector" => Provider::Shm,
            "NixlConnector" => Provider::Nixl,
            _ if cfg.tp_pair && edge.hunyuan_tp2() && cfg.paired() => Provider::Paired,
            "MooncakeStoreConnector" | "YuanrongConnector" if edge.store_cache() => {
                let profile = store::Profile::parse(config, cfg.recv as u32, Some(endpoint))?;
                if profile.identity != identity {
                    return Err(mismatch());
                }
                Provider::Store(Box::new(store::Link::open(profile, cfg.send)?))
            }
            _ => return Err(mismatch()),
        };
        Ok(Self {
            edge: edge.signature.clone(),
            identity,
            per_sample: edge.per_sample,
            collector: edge.collector.is_some(),
            provider,
        })
    }

    pub fn wire(&self, owner: &str, stream: &str) -> PyResult<String> {
        // Fixed-width ASCII prefix. The rest is the exact local worker ID
        // (including sample index or CFG role), never a path component.
        let mut digest = Sha256::new();
        digest.update(b"omni-kv-admission-1");
        digest.update(self.edge.as_bytes());
        digest.update(self.identity.as_bytes());
        if let Some(store) = self.store() {
            digest.update(store.generation()?.as_bytes());
        }
        digest.update([stream.len() as u8]);
        digest.update(stream.as_bytes());
        digest.update(owner.as_bytes());
        Ok(format!("{:x}", digest.finalize()))
    }

    pub fn check_stream(&self, owner: &str, stream: &str) -> PyResult<()> {
        if !valid_stream(owner, stream, self.collector) {
            return Err(mismatch());
        }
        Ok(())
    }
}

#[derive(serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct Ticket {
    version: u8,
    edge: String,
    identity: String,
    request: String,
    samples: Vec<Stream>,
    companions: BTreeMap<String, Stream>,
    contact: Option<Contact>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    store: Option<store::Ticket>,
}

impl Ticket {
    fn validate(&self, per_sample: bool, collector: bool) -> PyResult<()> {
        let n = self.samples.len();
        if self.version != if self.store.is_some() { 2 } else { 1 }
            || !hex(&self.edge, 64)
            || !hex(&self.identity, 64)
            || self.request.is_empty()
            || n == 0
            || (n > 1 && (!per_sample || !self.companions.is_empty()))
            || (!collector && !self.companions.is_empty())
        {
            return Err(mismatch());
        }
        let mut unique = HashSet::new();
        for (index, (owner, wire)) in self.samples.iter().enumerate() {
            let expected = if n == 1 {
                self.request.clone()
            } else {
                format!("{index}_{}", self.request)
            };
            if owner != &expected || !valid_stream(owner, wire, false) || !unique.insert(wire) {
                return Err(mismatch());
            }
        }
        for (role, (owner, wire)) in &self.companions {
            if !matches!(role.as_str(), "cfg_text" | "cfg_img")
                || *owner != format!("{}__{role}", self.request)
                || *wire != format!("{}__{role}", self.samples[0].1)
            {
                return Err(mismatch());
            }
        }
        if let Some((host, port)) = &self.contact {
            if matches!(host.as_str(), "" | "*" | "auto" | "0.0.0.0" | "::") || *port == 0 {
                return Err(mismatch());
            }
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn issue<'py>(
    py: Python<'py>,
    edge: &RequestEdge,
    identity: String,
    request: String,
    samples: Vec<Stream>,
    companions: BTreeMap<String, Stream>,
    contact: Option<Contact>,
    store: Option<store::Peers>,
) -> PyResult<Bound<'py, PyBytes>> {
    if !edge.cache || store.is_some() && (!edge.store_cache() || contact.is_some()) {
        return Err(mismatch());
    }
    let ticket = Ticket {
        version: if store.is_some() { 2 } else { 1 },
        edge: edge.signature.clone(),
        identity,
        request,
        samples,
        companions,
        contact,
        store: store.map(store::Ticket::issue).transpose()?,
    };
    ticket.validate(edge.per_sample, edge.collector.is_some())?;
    let bytes = serde_json::to_vec(&ticket).map_err(|_| mismatch())?;
    Ok(PyBytes::new(py, &bytes))
}

pub(super) struct Claim {
    logical_ids: Vec<String>,
    pub request: String,
    pub tag: String,
    pub address: Option<Address>,
    pub expires: std::cell::Cell<Option<Duration>>,
}

fn field<'py>(req: &Bound<'py, PyAny>, name: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
    if let Ok(job) = req.cast::<PyDict>() {
        Ok(job.get_item(name)?.filter(|v| !v.is_none()))
    } else {
        attr(req, name)
    }
}

fn receipt<'py>(req: &Bound<'py, PyAny>, request: &str) -> PyResult<(String, Bound<'py, PyBytes>)> {
    let value = field(req, "stage_payload_receipt")?
        .ok_or_else(mismatch)?
        .cast_into::<PyBytes>()?;
    let tag = StageTransfer::_bind(request, value.as_any())?;
    if field(req, "_stage_payload_tag")?
        .and_then(|v| v.extract::<String>().ok())
        .as_deref()
        != Some(tag.as_str())
        || field(req, "request_id")?
            .and_then(|v| v.extract::<String>().ok())
            .as_deref()
            != Some(request)
    {
        return Err(mismatch());
    }
    Ok((tag, value))
}

fn sender_address(req: &Bound<'_, PyAny>) -> PyResult<Option<Address>> {
    let sender = field(req, "kv_sender_info")?
        .map(|v| v.cast_into::<PyDict>())
        .transpose()?;
    if let Some(info) = &sender {
        if info.len() != 1 || !(info.contains(0)? || info.contains("0")?) {
            return Err(mismatch());
        }
    }
    Address::resolve(sender.as_ref(), Some(0))
}

impl Plan {
    pub(super) fn authorize(&mut self, req: &Bound<'_, PyAny>, binding: &Binding) -> PyResult<()> {
        let (tag, bytes) = receipt(req, &self.request)?;
        let ticket: Ticket = serde_json::from_slice(bytes.as_bytes()).map_err(|_| mismatch())?;
        ticket.validate(binding.per_sample, binding.collector)?;
        if self.request != ticket.request
            || ticket.edge != binding.edge
            || ticket.identity != binding.identity
            || ticket.samples.len() != self.primary
            || ticket.companions.len() != self.roles.len()
            || matches!(binding.provider, Provider::Nixl) != ticket.contact.is_some()
        {
            return Err(mismatch());
        }
        let expires = match (binding.store(), ticket.store.as_ref()) {
            (Some(link), Some(receipt)) => Some(receipt.validate(link)?),
            (None, None) => None,
            _ => return Err(mismatch()),
        };
        let address = sender_address(req)?;
        if ticket.contact != address.as_ref().map(|a| (a.host.clone(), a.port)) {
            return Err(mismatch());
        }
        let mut ids = ticket
            .samples
            .iter()
            .map(|(o, w)| binding.wire(o, w))
            .collect::<PyResult<Vec<_>>>()?;
        for (role, id) in self.roles.iter().zip(&self.ids[self.primary..]) {
            let (owner, wire) = ticket.companions.get(role).ok_or_else(mismatch)?;
            if owner != id {
                return Err(mismatch());
            }
            ids.push(binding.wire(owner, wire)?);
        }
        self.admission = Some(Claim {
            logical_ids: std::mem::take(&mut self.ids),
            request: ticket.request,
            tag,
            address,
            expires: std::cell::Cell::new(expires),
        });
        self.request = ids[0].clone();
        self.ids = ids;
        self.check_tag(req)
    }

    pub(super) fn check_tag(&self, req: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Some(claim) = &self.admission {
            if let Some(end) = claim.expires.get() {
                if monotonic()? >= end {
                    return Err(mismatch());
                }
            }
            if !req.is_instance_of::<PyDict>() {
                let live = Plan::read(req, &claim.request, !self.roles.is_empty())?;
                if live.ids != claim.logical_ids
                    || live.roles != self.roles
                    || live.primary != self.primary
                {
                    return Err(mismatch());
                }
            }
            if sender_address(req)? != claim.address || receipt(req, &claim.request)?.0 != claim.tag
            {
                return Err(mismatch());
            }
            if let Some(prompt) = field(req, "prompt")?.and_then(|v| v.cast_into::<PyDict>().ok()) {
                if prompt.contains("_stage_payload_transfer")?
                    || prompt.contains("_stage_receipt_transfer")?
                {
                    return Err(mismatch());
                }
            }
        }
        Ok(())
    }
}
