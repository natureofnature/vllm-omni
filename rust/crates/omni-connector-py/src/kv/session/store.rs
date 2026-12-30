// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! TP1 request-cache ownership for non-destructive object stores. Both
//! processes and the controller share a Linux monotonic clock. A fresh
//! link identifies each launch. No key is removed or reused during it.

use super::*;
use crate::provider::StoreLimits;
use sha2::{Digest, Sha256};
use std::io::Read;
use std::sync::OnceLock;

fn mismatch() -> PyErr {
    invalid("invalid, expired or replayed Store cache admission")
}

fn hexadecimal(s: &str, length: usize) -> bool {
    s.len() == length
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

pub(super) type Description = (String, String, u64);

pub(super) struct Profile {
    pub identity: String,
    pub signature: String,
    pub limits: StoreLimits,
}

impl Profile {
    pub fn parse(
        config: &Bound<'_, PyDict>,
        stage: u32,
        owner: Option<&NativeEndpoint>,
    ) -> PyResult<Self> {
        let settings = Settings::parse(config, false, 0, 1)?;
        let (role, send) = match stage {
            0 => ("sender", true),
            1 => ("receiver", false),
            _ => return Err(mismatch()),
        };
        if settings.role.as_deref() != Some(role)
            || settings.stage != Some(stage)
            || settings.send != send
            || settings.recv == send
            || settings.topo.sizes() != (1, 1, 0)
            || settings.source != Some(0)
            || settings.target != Some(1)
            || settings::flag(config, "enable_kv_async_prefetch")?
        {
            return Err(invalid(
                "Store cache requires resolved local TP1 roles and synchronous handoff",
            ));
        }
        let name = settings.connector.as_deref().ok_or_else(mismatch)?;
        let extra = required(config, "connector_config")?.cast_into::<PyDict>()?;
        let (identity, local, limits) =
            NativeEndpoint::store_cache_profile(name, &extra, stage, owner)?;
        // Identical wall time is insufficient: a different time namespace
        // can have a different CLOCK_MONOTONIC offset even on the same host.
        let boot = std::fs::read_to_string("/proc/sys/kernel/random/boot_id")?;
        let clock = std::fs::read_link("/proc/self/ns/time")?;
        let encoded = serde_json::to_vec(&(
            "omni-store-cache-v1",
            &boot,
            clock,
            &identity,
            local,
            limits,
        ))
        .map_err(|_| mismatch())?;
        let signature = format!("{:x}", Sha256::digest(encoded));
        Ok(Self {
            identity,
            signature,
            limits,
        })
    }

    pub fn describe(self) -> Description {
        (self.identity, self.signature, self.limits.ttl_ms)
    }
}

pub(super) struct Link {
    pub profile: Profile,
    pub incarnation: String,
    sending: bool,
    generation: OnceLock<String>,
}

pub(super) type Peers = (String, String, String, u64);

fn generation(signature: &str, sender: &str, receiver: &str) -> PyResult<String> {
    if !hexadecimal(signature, 64)
        || !hexadecimal(sender, 32)
        || !hexadecimal(receiver, 32)
        || sender == receiver
    {
        return Err(mismatch());
    }
    Ok(format!(
        "{:x}",
        Sha256::digest(format!("{signature}{sender}{receiver}"))
    ))
}

impl Link {
    pub fn open(profile: Profile, sending: bool) -> PyResult<Self> {
        let mut bytes = [0u8; 16];
        std::fs::File::open("/dev/urandom")?.read_exact(&mut bytes)?;
        Ok(Self {
            profile,
            incarnation: format!("{:032x}", u128::from_ne_bytes(bytes)),
            sending,
            generation: OnceLock::new(),
        })
    }

    pub fn report(&self, out: &Bound<'_, PyDict>) -> PyResult<()> {
        let info = PyDict::new(out.py());
        info.set_item("profile", &self.profile.signature)?;
        info.set_item("incarnation", &self.incarnation)?;
        info.set_item("ttl_ms", self.profile.limits.ttl_ms)?;
        out.set_item("store", info)
    }

    pub fn authorize(&self, peer: &Bound<'_, PyDict>) -> PyResult<()> {
        let info = required(peer, "store")?.cast_into::<PyDict>()?;
        if required(&info, "profile")?.extract::<&str>()? != self.profile.signature
            || required(&info, "ttl_ms")?.extract::<u64>()? != self.profile.limits.ttl_ms
        {
            return Err(mismatch());
        }
        let other = required(&info, "incarnation")?.extract::<String>()?;
        let (src, dst) = if self.sending {
            (&self.incarnation, &other)
        } else {
            (&other, &self.incarnation)
        };
        let epoch = generation(&self.profile.signature, src, dst)?;
        if self.generation.get_or_init(|| epoch.clone()) != &epoch {
            return Err(mismatch());
        }
        Ok(())
    }

    pub fn generation(&self) -> PyResult<&str> {
        self.generation
            .get()
            .map(String::as_str)
            .ok_or_else(mismatch)
    }

    pub fn end(&self) -> PyResult<Duration> {
        deadline(Duration::from_millis(self.profile.limits.ttl_ms))
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Ticket {
    generation: String,
    expires_ns: u64,
}

impl Ticket {
    pub fn issue((profile, src, dst, ttl_ms): Peers) -> PyResult<Self> {
        if !(1..=600_000).contains(&ttl_ms) {
            return Err(mismatch());
        }
        let end = deadline(Duration::from_millis(ttl_ms))?;
        Ok(Self {
            generation: generation(&profile, &src, &dst)?,
            expires_ns: end.as_nanos().try_into().map_err(|_| mismatch())?,
        })
    }

    pub fn validate(&self, link: &Link) -> PyResult<Duration> {
        let end = Duration::from_nanos(self.expires_ns);
        if self.generation != link.generation()? || end <= monotonic()? || end > link.end()? {
            return Err(mismatch());
        }
        Ok(end)
    }
}

/// A confirmed miss can be retried with the same ticket until its
/// original expiry. Keep the owner's digest between calls so abort still
/// reaches this admission after the foreground Flight is gone.
#[derive(Clone, PartialEq)]
pub(super) struct Retry {
    owner: [u8; 32],
    tag: String,
}

#[derive(PartialEq)]
enum Phase {
    Reserved,
    Writing,
    Published,
    Reading,
    Retry(Retry),
    Consumed,
    Failed,
    Aborted,
}

/// Lifetime ledger. A deadline never frees a key or byte charge. In
/// particular, an SDK timeout is not evidence that nothing was written.
#[derive(Default)]
pub(super) struct Ledger {
    keys: HashMap<String, Phase>,
    bytes: u64,
}

impl Ledger {
    pub fn reserve(&mut self, link: &Link, stream: &str) -> PyResult<()> {
        link.generation()?;
        if self.keys.len() >= link.profile.limits.max_keys || self.keys.contains_key(stream) {
            return Err(failed(
                "Store cache key already used or lifetime budget exceeded",
            ));
        }
        self.keys.insert(stream.to_owned(), Phase::Reserved);
        Ok(())
    }

    pub fn charge(&mut self, link: &Link, bytes: usize) -> PyResult<()> {
        self.bytes = self
            .bytes
            .checked_add(bytes as u64)
            .filter(|v| *v <= link.profile.limits.max_bytes)
            .ok_or_else(|| failed("Store cache cumulative byte budget exceeded"))?;
        Ok(())
    }

    pub fn write(&mut self, link: &Link, stream: &str, size: usize) -> PyResult<()> {
        if self.keys.get(stream) != Some(&Phase::Reserved) {
            return Err(mismatch());
        }
        self.charge(link, size)?;
        self.keys.insert(stream.to_owned(), Phase::Writing);
        Ok(())
    }

    pub fn finish_write(&mut self, stream: &str, ok: bool) {
        if let Some(phase @ Phase::Writing) = self.keys.get_mut(stream) {
            *phase = if ok { Phase::Published } else { Phase::Failed };
        }
    }

    pub fn cancel(&mut self, stream: &str) {
        if let Some(phase) = self.keys.get_mut(stream) {
            if matches!(phase, Phase::Writing | Phase::Reserved) {
                *phase = Phase::Aborted;
            }
        }
    }

    pub fn abort_retries(&mut self, ids: &HashSet<String>) {
        let owners: HashSet<[u8; 32]> = ids
            .iter()
            .map(|id| Sha256::digest(id.as_bytes()).into())
            .collect();
        for phase in self.keys.values_mut() {
            if matches!(phase, Phase::Retry(token) if owners.contains(&token.owner)) {
                *phase = Phase::Aborted;
            }
        }
    }

    pub fn read(
        &mut self,
        link: &Link,
        ids: &[String],
        claim: &admission::Claim,
    ) -> PyResult<Retry> {
        let token = Retry {
            owner: Sha256::digest(claim.request.as_bytes()).into(),
            tag: claim.tag.clone(),
        };
        let mut count = self.keys.len();
        for id in ids {
            match self.keys.get(id) {
                None => count += 1,
                Some(Phase::Retry(original)) if *original == token => {}
                _ => return Err(mismatch()),
            }
        }
        if count > link.profile.limits.max_keys {
            return Err(failed("Store cache lifetime fence budget exceeded"));
        }
        for id in ids {
            self.keys.insert(id.clone(), Phase::Reading);
        }
        Ok(token)
    }

    pub fn finish_read(&mut self, id: &str, aborted: bool, ok: bool, retry: Option<&Retry>) {
        if let Some(phase @ Phase::Reading) = self.keys.get_mut(id) {
            *phase = if aborted {
                Phase::Aborted
            } else if ok {
                Phase::Consumed
            } else if let Some(token) = retry {
                Phase::Retry(token.clone())
            } else {
                Phase::Failed
            };
        }
    }

    pub fn stats(&self) -> [(&'static str, u64); 9] {
        let count = |p| self.keys.values().filter(|v| **v == p).count() as u64;
        [
            ("store_fences", self.keys.len() as u64),
            ("store_bytes", self.bytes),
            ("store_reserved", count(Phase::Reserved)),
            (
                "store_retry",
                self.keys
                    .values()
                    .filter(|phase| matches!(phase, Phase::Retry(_)))
                    .count() as u64,
            ),
            (
                "store_active",
                count(Phase::Reading) + count(Phase::Writing),
            ),
            ("store_published", count(Phase::Published)),
            ("store_consumed", count(Phase::Consumed)),
            ("store_failed", count(Phase::Failed)),
            ("store_aborted", count(Phase::Aborted)),
        ]
    }
}

const MAGIC: &[u8; 8] = b"OKVSTORE";
const PREFIX: usize = 8 + 32 + 8 + 8;
const HEADER: usize = PREFIX + 32;

/// The inner request is itself bound to both incarnations, the signed
/// edge, the internal stream and its exact sample or companion owner.
pub(super) fn frame<'py>(
    raw: &Bound<'py, PyBytes>,
    key: &str,
    end: Duration,
    limit: u64,
) -> PyResult<Bound<'py, PyBytes>> {
    let bytes = raw.as_bytes();
    let size = bytes
        .len()
        .checked_add(HEADER)
        .filter(|n| *n as u64 <= limit)
        .ok_or_else(|| failed("Store cache frame exceeds cumulative byte budget"))?;
    let expires = u64::try_from(end.as_nanos()).map_err(|_| mismatch())?;
    let py = raw.py();
    // Stage the exact immutable SDK argument before dispatch admission.
    PyBytes::new_with(py, size, |frame| {
        py.detach(|| {
            frame[..8].copy_from_slice(MAGIC);
            frame[8..40].copy_from_slice(&Sha256::digest(key.as_bytes()));
            frame[40..48].copy_from_slice(&expires.to_le_bytes());
            frame[48..PREFIX].copy_from_slice(&(bytes.len() as u64).to_le_bytes());
            let digest = Sha256::new()
                .chain_update(&frame[..PREFIX])
                .chain_update(bytes)
                .finalize();
            frame[PREFIX..HEADER].copy_from_slice(&digest);
            frame[HEADER..].copy_from_slice(bytes);
        });
        Ok(())
    })
}

pub(super) fn decode<'py>(
    raw: &Bound<'py, PyAny>,
    key: &str,
    link: &Link,
    plan: &Plan,
) -> PyResult<Packet<'py>> {
    let bytes = raw.cast::<PyBytes>()?.as_bytes();
    if bytes.len() <= HEADER
        || &bytes[..8] != MAGIC
        || bytes[8..40] != Sha256::digest(key.as_bytes())[..]
    {
        return Err(mismatch());
    }
    let end = Duration::from_nanos(u64::from_le_bytes(bytes[40..48].try_into().unwrap()));
    let size = u64::from_le_bytes(bytes[48..56].try_into().unwrap());
    let data = &bytes[HEADER..];
    if size != data.len() as u64 || end > link.end()? || end <= monotonic()? {
        return Err(mismatch());
    }
    let digest = raw.py().detach(|| {
        Sha256::new()
            .chain_update(&bytes[..PREFIX])
            .chain_update(data)
            .finalize()
    });
    if bytes[PREFIX..HEADER] != digest[..] {
        return Err(invalid("Store cache payload integrity check failed"));
    }
    let packet = wire::decode_host(raw.py(), data)?;
    if end <= monotonic()? {
        return Err(mismatch());
    }
    let expiry = &plan.admission.as_ref().ok_or_else(mismatch)?.expires;
    expiry.set(Some(expiry.get().ok_or_else(mismatch)?.min(end)));
    Ok(packet)
}
