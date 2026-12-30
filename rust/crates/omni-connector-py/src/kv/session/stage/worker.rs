// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! The engine authorizes the actual ordered producer on every receiving
//! rank before admission. Per-request receipts carry only that frozen
//! origin and one internally assigned stream, never prompt-provided keys.
use super::*;
use serde::{Deserialize, Serialize};

const PREFIX: &[u8] = b"omni-worker-v1\0";

#[derive(Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Contact {
    host: String,
    port: u16,
    incarnation: String,
}

#[derive(Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(super) struct Origin {
    from: u32,
    to: u32,
    replica: u32,
    provider: String,
    scope: String,
    identity: String,
    atomic: bool,
    contact: Option<Contact>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Source {
    origin: Origin,
    request: String,
    stream: String,
    sample: usize,
    frame: Option<String>,
}

fn hex(s: &str, size: usize) -> bool {
    s.len() == size
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

impl Source {
    fn physical_key(&self) -> PyResult<String> {
        let stream = self.stream.as_bytes();
        if self.request.is_empty()
            || self.sample != 0
            || !hex(&self.stream, 32)
            || stream[12] != b'4'
            || !b"89ab".contains(&stream[16])
        {
            return Err(invalid("invalid native worker source admission"));
        }
        let origin = &self.origin;
        let wire = format!("{}_{}_0", self.stream, origin.from);
        crate::provider::physical_key(
            &origin.provider,
            &origin.scope,
            &wire,
            origin.from,
            origin.to,
        )
        .map_err(invalid)
    }
}

fn candidate<'py>(
    stage: &StageTransfer,
    (from, to, replica): (u32, u32, u32),
    (provider, scope): (String, String),
    report: &Bound<'py, PyDict>,
) -> PyResult<(Origin, Vec<u8>)> {
    stage.owner.check()?;
    if stage.source != Some(from)
        || stage.stage != to
        || from.checked_add(1) != Some(to)
        || replica != 0
        || !stage.supported
        || stage.inputs.is_empty()
        || scope.is_empty()
        || stage.owner.cfg.connector.as_ref() != Some(&provider)
        || stage.scope.as_ref() != Some(&scope)
    {
        return Err(invalid(
            "ordered worker source does not match diffusion stage",
        ));
    }
    let identity = required(report, "shared_sha256")?.extract::<String>()?;
    let atomic = required(report, "atomic")?.extract::<bool>()?;
    if settings::integer(&required(report, "source")?)? != from
        || settings::integer(&required(report, "target")?)? != to
        || required(report, "name")?.extract::<String>()? != provider
        || required(report, "scope")?.extract::<String>()? != scope
        || required(report, "async_chunk")?.extract::<bool>()?
        || !hex(&identity, 64)
        || (provider == "SharedMemoryConnector" && atomic != stage.atomic)
    {
        return Err(invalid(
            "expected the full-payload worker on this diffusion edge",
        ));
    }
    let bound = report.get_item("bound")?.filter(|v| !v.is_none());
    let contact = if provider == "NixlConnector" {
        let receipt = bound
            .as_ref()
            .ok_or_else(|| invalid("missing ordered NIXL contact"))?
            .cast::<PyDict>()?;
        let number = |name| settings::integer(&required(receipt, name)?);
        let field = |name| required(receipt, name)?.extract::<String>();
        let host = field("host")?;
        let port = number("zmq_port")?;
        let incarnation = field("incarnation")?;
        if number("source")? != from
            || number("target")? != to
            || number("replica_id")? != replica
            || number("rank")? != 0
            || field("purpose")? != "request_forwarding"
            || field("scope")? != scope
            || field("provider")? != provider
            || !route::concrete(&host)
            || !(1..=65535).contains(&port)
            || !hex(&incarnation, 32)
            || stage
                .peer
                .as_ref()
                .is_some_and(|v| v.host != host || u32::from(v.port) != port)
        {
            return Err(invalid(
                "wrong ordered NIXL contact for this diffusion edge",
            ));
        }
        Some(Contact {
            host,
            port: port as u16,
            incarnation,
        })
    } else {
        if bound.is_some() {
            return Err(invalid("unexpected ordered endpoint address"));
        }
        None
    };

    let origin = Origin {
        from,
        to,
        replica,
        provider,
        scope,
        contact,
        identity,
        atomic,
    };
    if stage.worker.get().is_some_and(|known| known != &origin) {
        return Err(invalid("worker origin already sealed"));
    }
    let encoded = serde_json::to_vec(&origin).map_err(|e| invalid(e.to_string()))?;
    Ok((origin, encoded))
}

pub(super) fn authorize<'py>(
    stage: &StageTransfer,
    edge: &Bound<'py, PyAny>,
    provider: &Bound<'py, PyAny>,
    report: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyBytes>> {
    let py = report.py();
    let (origin, encoded) = stage.vote(
        py,
        "stage worker binding",
        (|| {
            // Msgpack transports tuple arguments as lists.
            let [source, target, replica] = edge.extract::<[u32; 3]>()?;
            let [name, scope] = provider.extract::<[String; 2]>()?;
            candidate(
                stage,
                (source, target, replica),
                (name, scope),
                report.cast()?,
            )
        })(),
        |(_, bytes)| vec![format!("{:x}", Sha256::digest(bytes))],
    )?;
    // The rank-zero probe can release the GIL. Use the agreed immutable
    // contact, then seal all ranks only after the probe succeeds everywhere.
    let check = (|| {
        if let (true, Some(address), None) = (stage.leader(), &origin.contact, stage.worker.get()) {
            let bound = PyDict::new(py);
            bound.set_item("host", &address.host)?;
            bound.set_item("zmq_port", address.port)?;
            bound.set_item("incarnation", &address.incarnation)?;
            stage
                .owner
                .endpoint()?
                .verify_ordered_source(py, &bound, &origin.identity)?;
        } else if stage.leader() && origin.contact.is_none() && stage.worker.get().is_none() {
            stage.owner.endpoint()?.verify_ordered_provider(
                py,
                (origin.from, origin.to),
                (&origin.provider, &origin.scope),
                &origin.identity,
            )?;
        }
        stage.owner.check()
    })();
    stage.vote(py, "stage worker source probe", check, |_| vec![])?;
    // The session serializes this turn with every other authorization.
    stage.worker.get_or_init(|| origin);
    Ok(PyBytes::new(py, &encoded))
}

pub(super) fn issue<'py>(
    prompt: &Bound<'py, PyDict>,
    id: &str,
    stream: &str,
    (from, to, replica, sample): (u32, u32, u32, usize),
    origin: &Bound<'py, PyBytes>,
    frame: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyBytes>)> {
    let origin: Origin =
        serde_json::from_slice(origin.as_bytes()).map_err(|e| invalid(e.to_string()))?;
    if prompt.contains(HANDLE)?
        || prompt.contains(MARKER)?
        || (from, to, replica) != (origin.from, origin.to, origin.replica)
    {
        return Err(invalid("conflicting native worker handoff"));
    }
    let frame = frame
        .map(|v| {
            if let Ok(prepared) = v.cast::<public::PreparedFrame>() {
                Ok(prepared.get().digest.clone())
            } else {
                receipt::marker(v)
            }
        })
        .transpose()?;
    let source = Source {
        request: id.into(),
        stream: stream.into(),
        origin,
        sample,
        frame,
    };
    source.physical_key()?;
    let mut encoded = PREFIX.to_vec();
    serde_json::to_writer(&mut encoded, &source).map_err(|e| invalid(e.to_string()))?;
    let receipt = PyBytes::new(prompt.py(), &encoded);
    let staged = prompt.copy()?;
    staged.set_item(MARKER, receipt::marker(&receipt)?)?;
    Ok((staged, receipt))
}

pub(super) struct Verified<'py> {
    pub route: route::Route<'py>,
    pub frame: Option<Bound<'py, PyBytes>>,
    pub digest: String,
}

pub(super) fn verify<'py>(
    stage: &StageTransfer,
    req: &Bound<'py, PyAny>,
    id: &str,
    prompt: &Bound<'py, PyDict>,
) -> PyResult<Option<Verified<'py>>> {
    let Some(origin) = stage.worker.get() else {
        return Ok(None);
    };
    let raw = attr(req, "stage_payload_receipt")?
        .ok_or_else(|| invalid("missing authorized worker input"))?
        .cast_into::<PyBytes>()?;
    let encoded = raw
        .as_bytes()
        .strip_prefix(PREFIX)
        .ok_or_else(|| invalid("invalid worker input format"))?;
    let digest = receipt::marker(&raw)?;
    if prompt.contains(HANDLE)?
        || required(prompt, MARKER)?.extract::<String>()? != digest
        || attr(req, "_stage_payload_tag")?
            .map(|v| v.extract::<String>())
            .transpose()?
            != Some(StageTransfer::_bind(id, &raw)?)
    {
        return Err(invalid("untrusted or changed native worker input"));
    }
    let source: Source = serde_json::from_slice(encoded).map_err(|e| invalid(e.to_string()))?;
    // The external model ID is not a routing key for ordered frames.
    if source.request != id || &source.origin != origin {
        return Err(invalid("worker input does not match the authorized edge"));
    }
    let key = source.physical_key()?;
    let frame = attr(req, "payload_sender_info")?
        .map(|v| v.cast_into::<PyBytes>())
        .transpose()?;
    if source.frame != frame.as_ref().map(|v| receipt::marker(v)).transpose()? {
        return Err(invalid("missing or altered worker frame"));
    }
    // Reading payload_sender_info can yield to a request replacement.
    // Keep the digest from the bytes we actually parsed.
    if !req.getattr("stage_payload_receipt")?.is(&raw)
        || required(prompt, MARKER)?.extract::<String>()? != digest
        || !req.getattr("prompt")?.is(prompt)
    {
        return Err(invalid("worker input changed during verification"));
    }
    let metadata = if let Some(c) = &origin.contact {
        let meta = PyDict::new(req.py());
        meta.set_item("source_host", &c.host)?;
        meta.set_item("source_port", c.port)?;
        meta.set_item("ordered_incarnation", &c.incarnation)?;
        meta.set_item("ordered_identity", &origin.identity)?;
        Some(meta)
    } else {
        None
    };
    Ok(Some(Verified {
        digest,
        route: route::Route {
            key,
            from: origin.from.to_string(),
            to: origin.to.to_string(),
            metadata,
            explicit: None,
        },
        frame,
    }))
}

/// Full model output uses a scalar torch.bool, while prebuilt terminal
/// frames may use a plain bool. Neither truthy integers nor partial
/// segment markers establish completion of a full request.
pub(super) fn validate_frame(payload: &Bound<'_, PyDict>) -> PyResult<()> {
    let meta = required(payload, "meta")?;
    let flag = required(meta.cast::<PyDict>()?, "finished")?;
    let finished = if flag.is_instance_of::<pyo3::types::PyBool>() {
        flag.extract::<bool>()?
    } else {
        let torch = payload.py().import("torch")?;
        flag.is_instance(&torch.getattr("Tensor")?)?
            && flag.getattr("dtype")?.is(torch.getattr("bool")?)
            && flag.getattr("ndim")?.extract::<usize>()? == 0
            && flag.call_method0("item")?.extract::<bool>()?
    };
    if !finished {
        return Err(invalid(
            "worker diffusion input must be a terminal full payload",
        ));
    }
    Ok(())
}
