// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Stage collectives only carry status, routing labels and packed uint8
//! tensors. All KV packet construction and interpretation remains native.
use super::*;

#[derive(Default)]
pub(super) struct Group {
    pub rank: usize,
    pub size: usize,
    handle: Option<Py<PyAny>>,
}

impl Group {
    pub(super) fn read(raw: &Bound<'_, PyDict>, name: &str) -> PyResult<Self> {
        let Some(group) = raw.get_item(name)?.filter(|g| !g.is_none()) else {
            return Ok(Self {
                size: 1,
                ..Self::default()
            });
        };
        let size = group.getattr("world_size")?.extract()?;
        let rank = group.getattr("rank_in_group")?.extract::<usize>()?;
        if rank >= size {
            return Err(invalid(format!("invalid {name} collective rank")));
        }
        Ok(Self {
            size,
            rank,
            handle: Some(group.unbind()),
        })
    }

    pub(super) fn handle<'py>(&self, py: Python<'py>) -> PyResult<&Bound<'py, PyAny>> {
        self.handle
            .as_ref()
            .map(|v| v.bind(py))
            .ok_or_else(|| failed("missing KV collective"))
    }

    /// Never include another DP replica in TP agreement. After a claim,
    /// asymmetric success is terminal for every member, including misses.
    pub(super) fn agree(&self, py: Python<'_>, signature: &Signature) -> PyResult<bool> {
        if self.size <= 1 {
            return Ok(signature.1 >= 0);
        }
        let group = self.handle(py)?;
        if self.rank == 0 {
            let mut good = signature.1 >= 0;
            for rank in 1..self.size {
                let other = group.call_method1("recv_object", (rank,))?;
                good &= other.extract::<Signature>().is_ok_and(|s| s == *signature);
            }
            group.call_method1("broadcast_object", (good, 0))?;
            Ok(good)
        } else {
            group.call_method1("send_object", (signature.clone(), 0))?;
            group
                .call_method1("broadcast_object", (py.None(), 0))?
                .extract()
        }
    }
}

pub(super) struct Groups {
    pub tp: Group,
    pub world: Group,
    pub cfg: Group,
    pub sp: Group,
}

type ResultBatch<'py> = PyResult<Option<Batch<'py>>>;
type Signature = (String, i8, Vec<String>);

fn signature(request: &str, local: &ResultBatch<'_>) -> PyResult<Signature> {
    let batch = match local {
        Ok(Some(batch)) => batch,
        Ok(None) => return Ok((request.to_owned(), 0, vec![])),
        Err(_) => return Ok((request.to_owned(), -1, vec![])),
    };
    let mut names = vec![format!("primary={} roles={:?}", batch.primary, batch.roles)];
    for packet in &batch.entries {
        names.push(packet.request.clone());
        let seq = packet
            .metadata
            .get_item("seq_len")?
            .map(|v| v.extract::<usize>())
            .transpose()?;
        for k in ["seq_len", "num_layers", "block_size", "dtype"] {
            let v = packet
                .metadata
                .get_item(k)?
                .map(|v| v.repr().map(|s| s.to_string()))
                .transpose()?;
            names.push(format!("{k}={v:?}"));
        }
        let mut tokens = seq;
        for slots in &packet.layers {
            names.push(format!("layers={}", slots.len()));
            for slot in slots {
                if let Some(tensor) = slot {
                    let mut dims = shape(tensor)?;
                    let n = *dims
                        .first()
                        .ok_or_else(|| invalid("missing KV token dimension"))?;
                    if tokens.is_some_and(|expected| n != expected) {
                        return Err(invalid(
                            "KV token count disagrees with seq_len or other layers",
                        ));
                    }
                    tokens = Some(n);
                    // Axis 1 is rank-local. Unequal head counts are valid,
                    // unequal token counts or per-head layouts are not.
                    if let Some(heads) = dims.get_mut(1) {
                        *heads = 0;
                    }
                    names.push(format!("{}:{dims:?}", tensor.getattr("dtype")?.str()?));
                } else {
                    names.push("absent".to_owned())
                }
            }
        }
    }
    Ok((request.to_owned(), 1, names))
}

fn status<'py>(py: Python<'py>, request: &str, value: i8) -> PyResult<Bound<'py, PyDict>> {
    let header = PyDict::new(py);
    header.set_item("status", value)?;
    header.set_item("request", request)?;
    Ok(header)
}

fn pack<'py>(
    py: Python<'py>,
    request: &str,
    local: &ResultBatch<'py>,
) -> PyResult<Bound<'py, PyDict>> {
    let batch = match local {
        Ok(Some(batch)) => batch,
        Ok(None) => return status(py, request, 0),
        Err(_) => return status(py, request, -1),
    };
    let header = status(py, request, 1)?;
    header.set_item("primary", batch.primary)?;
    header.set_item("roles", &batch.roles)?;
    header.set_item("active", &batch.active)?;
    header.set_item("bytes", batch.bytes)?;
    header.set_item("count", batch.entries.len())?;
    for (i, entry) in batch.entries.iter().enumerate() {
        header.set_item(format!("packet{i}"), wire::encode_tensor(entry.clone())?)?;
    }
    Ok(header)
}

fn unpack<'py>(
    request: &str,
    raw: &Bound<'py, PyAny>,
    device: Option<&Bound<'py, PyAny>>,
) -> ResultBatch<'py> {
    let dict = raw.cast::<PyDict>()?;
    if !required(dict, "request")?.eq(request)? {
        return Err(invalid("KV collective request mismatch"));
    }
    match required(dict, "status")?.extract::<i8>()? {
        0 => return Ok(None),
        1 => (),
        _ => return Err(failed("peer failed receiving or preparing KV")),
    }
    let primary = required(dict, "primary")?.extract::<usize>()?;
    let roles = required(dict, "roles")?.extract::<Vec<String>>()?;
    let active = required(dict, "active")?.extract::<Option<String>>()?;
    let count = required(dict, "count")?.extract::<usize>()?;
    let expected = match active.as_deref() {
        Some("") => 0,
        Some(role) if roles.iter().any(|r| r == role) => 1,
        Some(_) => return Err(invalid("KV collective assigned unknown CFG role")),
        None => roles.len(),
    };
    if primary == 0 || primary.checked_add(expected) != Some(count) || count > dict.len() {
        return Err(invalid("KV collective sample or role count mismatch"));
    }
    let mut entries = Vec::with_capacity(count);
    for i in 0..count {
        let raw = required(dict, &format!("packet{i}"))?;
        let mut packet = wire::decode(&raw)?;
        if i < primary {
            let id = if primary == 1 {
                request.to_owned()
            } else {
                kv::sample_id(request, i)
            };
            if packet.request != id {
                return Err(invalid("KV collective sample ID mismatch"));
            }
        }
        if let Some(device) = device {
            for tensor in packet.layers.iter_mut().flatten().flatten() {
                *tensor = tensor.call_method1("to", (device,))?;
            }
        }
        entries.push(packet);
    }
    Ok(Some(Batch {
        primary,
        roles,
        active,
        entries,
        bytes: required(dict, "bytes")?.extract()?,
    }))
}

impl<'py> Batch<'py> {
    fn assigned(&self, rank: usize, size: usize) -> PyResult<Self> {
        if self.roles.is_empty() && size == 2 {
            return Ok(self.clone());
        }
        if self.roles.len() + 1 != size {
            return Err(invalid("CFG rank count does not match KV companions"));
        }
        let mut out = self.clone();
        out.entries.truncate(self.primary);
        let active = if rank == 0 {
            String::new()
        } else {
            out.entries
                .push(self.entries[self.primary + rank - 1].clone());
            self.roles[rank - 1].clone()
        };
        out.active = Some(active);
        Ok(out)
    }
}

impl Group {
    fn broadcast<'py>(
        &self,
        py: Python<'py>,
        request: &str,
        mut local: ResultBatch<'py>,
        device: Option<&Bound<'py, PyAny>>,
    ) -> ResultBatch<'py> {
        if self.size <= 1 {
            return local;
        }
        let group = self.handle(py)?;
        if self.rank == 0 {
            let data = match pack(py, request, &local) {
                Ok(data) => data,
                Err(e) => {
                    local = Err(e);
                    status(py, request, -1)?
                }
            };
            group.call_method1("broadcast_tensor_dict", (data, 0))?;
            local
        } else {
            let result = group.call_method1("broadcast_tensor_dict", (py.None(), 0))?;
            local?;
            unpack(request, &result, device)
        }
    }

    fn scatter<'py>(
        &self,
        py: Python<'py>,
        request: &str,
        mut local: ResultBatch<'py>,
        device: Option<&Bound<'py, PyAny>>,
    ) -> ResultBatch<'py> {
        if self.size <= 1 {
            return local;
        }
        let group = self.handle(py)?;
        if self.rank != 0 {
            let result = group.call_method1("recv_tensor_dict", (0,))?;
            local?;
            return unpack(request, &result, device);
        }
        // Finish *all* packing first. Even a malformed last branch must
        // leave every follower with a matching collective and a verdict.
        let mut packets = Vec::new();
        if let Ok(Some(batch)) = &local {
            let prepared = (|| {
                let root = batch.assigned(0, self.size)?;
                for rank in 1..self.size {
                    packets.push(pack(
                        py,
                        request,
                        &Ok(Some(batch.assigned(rank, self.size)?)),
                    )?);
                }
                Ok(Some(root))
            })();
            local = prepared;
        }
        let empty = status(py, request, if local.is_err() { -1 } else { 0 })?;
        for rank in 1..self.size {
            let packet = if matches!(local, Ok(Some(_))) {
                &packets[rank - 1]
            } else {
                &empty
            };
            if let Err(error) = group.call_method1("send_tensor_dict", (packet, rank)) {
                local = Err(error);
            }
        }
        local
    }
}

fn tp_active(topology: Topology) -> bool {
    let (from, to, _) = topology.sizes();
    from > 1 || to > 1
}

impl Groups {
    pub fn read(raw: &Bound<'_, PyDict>) -> PyResult<Self> {
        Ok(Self {
            world: Group::read(raw, "world")?,
            cfg: Group::read(raw, "cfg")?,
            sp: Group::read(raw, "sp")?,
            tp: Group::read(raw, "tp")?,
        })
    }

    pub fn reader(&self, topology: Topology) -> bool {
        if tp_active(topology) {
            self.cfg.rank == 0 && self.sp.rank == 0
        } else {
            self.world.rank == 0
        }
    }

    /// All ranks enter this control vote, even those without a live
    /// session or a usable request. No reader may claim before the vote.
    pub(super) fn admit(
        &self,
        py: Python<'_>,
        topology: Topology,
        plan: PyResult<Option<&Plan>>,
    ) -> PyResult<()> {
        let vote = match &plan {
            Ok(Some(plan)) => {
                let mut fields = vec![format!("primary={} roles={:?}", plan.primary, plan.roles)];
                fields.extend(plan.ids.iter().cloned());
                if let Some(tag) = &plan.admission {
                    fields.push(tag.tag.clone());
                }
                (plan.request.clone(), 1, fields)
            }
            Ok(None) => (String::new(), 0, vec![]),
            Err(_) => (String::new(), -1, vec![]),
        };
        let admitted = self.vote(py, tp_active(topology), vote)?;
        plan?;
        if !admitted {
            return Err(failed("inconsistent KV collective admission"));
        }
        Ok(())
    }

    fn vote(&self, py: Python<'_>, active: bool, mut vote: Signature) -> PyResult<bool> {
        if !active {
            return self.world.agree(py, &vote);
        }
        for group in [&self.sp, &self.cfg, &self.tp] {
            if !group.agree(py, &vote)? {
                vote.1 = -1;
            }
        }
        Ok(vote.1 >= 0)
    }

    pub fn distribute<'py>(
        &self,
        req: &Bound<'py, PyAny>,
        topology: Topology,
        flight: &Flight<'_>,
        plan: &Plan,
        mut local: ResultBatch<'py>,
        device: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<bool> {
        let py = req.py();
        let request = flight.request.as_str();
        let active = tp_active(topology);
        if active {
            if self.reader(topology) && self.tp.size > 1 {
                let vote = match signature(request, &local) {
                    Ok(s) => s,
                    Err(e) => {
                        local = Err(e);
                        (request.to_owned(), -1, vec![])
                    }
                };
                if !self.tp.agree(py, &vote)? && local.is_ok() {
                    local = Err(failed("TP KV receive outcomes diverged"));
                }
            }
            if self.sp.rank == 0 {
                local = self.cfg.scatter(py, request, local, device);
            }
            local = self.sp.broadcast(py, request, local, device);
        } else {
            local = self.world.broadcast(py, request, local, device);
        }
        let result = local.and_then(|value| {
            flight.check()?;
            match value {
                Some(batch) => {
                    batch.verify(plan, self.cfg.rank, if active { self.cfg.size } else { 1 })?;
                    let applied = batch.install(req)?;
                    plan.check_tag(req)?;
                    flight.check()?;
                    Ok(Some(applied))
                }
                None if plan.admission.is_some() => {
                    Err(failed("required native KV prefix not received"))
                }
                None => Ok(None),
            }
        });
        // A post-read decode or application failure on a follower must
        // propagate before *any* rank enters model computation.
        let vote = (
            request.to_owned(),
            match &result {
                Ok(Some(_)) => 1,
                Ok(None) => 0,
                Err(_) => -1,
            },
            Vec::new(),
        );
        if !self.vote(py, active, vote)? && result.is_ok() {
            return Err(failed("peer failed receiving or applying KV"));
        }
        if let Some(saved) = result? {
            // Only the one-rank Store profile has an expiry. Receipt
            // validation calls Python request accessors and may have
            // stalled. Keep the rollback guard until the actual commit.
            if let Some(end) = plan.admission.as_ref().and_then(|a| a.expires.get()) {
                if monotonic()? >= end {
                    return Err(failed("Store cache expired before commit"));
                }
            }
            saved.commit();
            Ok(true)
        } else {
            Ok(false)
        }
    }
}

/// KV and diffusion share coordinators. The model thread enters one
/// synchronous operation at a time. A background KV job never enters.
/// Keep only a reservation across Python calls, never a mutex guard.
pub(super) struct Turn<'a>(&'a Session);

impl Session {
    pub(super) fn collective(&self, py: Python<'_>) -> Turn<'_> {
        py.detach(|| {
            let guard = self.state.lock().unwrap();
            let mut state = self.changed.wait_while(guard, |s| s.collective).unwrap();
            state.collective = true;
        });
        Turn(self)
    }
}

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        self.0.state.lock().unwrap().collective = false;
        self.0.changed.notify_all();
    }
}
