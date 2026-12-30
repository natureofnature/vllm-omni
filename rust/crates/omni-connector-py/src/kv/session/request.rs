// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Translate diffusion request fields into one ordered read set. Applying
//! those results is the only point at which the live request is mutated.
use super::*;

pub(super) fn dummy(id: &str) -> bool {
    id == "dummy_req_id" || id.starts_with("dummy_req_id/")
}

pub(super) fn id(req: &Bound<'_, PyAny>) -> PyResult<Option<String>> {
    attr(req, "request_id")?
        .map(|v| v.extract::<String>())
        .transpose()
}

pub(super) struct Plan {
    pub admission: Option<admission::Claim>,
    pub request: String,
    pub ids: Vec<String>,
    pub primary: usize,
    pub roles: Vec<String>,
}

impl Plan {
    pub fn single(request: &str) -> PyResult<Self> {
        if request.is_empty() {
            return Err(invalid("empty KV request ID"));
        }
        Ok(Self {
            admission: None,
            request: request.to_owned(),
            ids: vec![request.to_owned()],
            primary: 1,
            roles: Vec::new(),
        })
    }

    pub(super) fn read(req: &Bound<'_, PyAny>, request: &str, collector: bool) -> PyResult<Self> {
        let mut plan = Self::single(request)?;
        let Some(params) = attr(req, "sampling_params")? else {
            return Ok(plan);
        };
        if let Some(extra) = attr(&params, "extra_args")? {
            if let Some(n) = extra
                .cast::<PyDict>()?
                .get_item("omni_per_sample_kv_count")?
            {
                let count = settings::integer(&n)? as usize;
                let limit = req
                    .py()
                    .import("vllm.envs")?
                    .getattr("VLLM_MAX_N_SEQUENCES")?
                    .extract::<usize>()?;
                if count == 0 || count > limit {
                    return Err(invalid("KV sample count outside VLLM_MAX_N_SEQUENCES"));
                }
                if count > 1 {
                    plan.ids.clear();
                    plan.ids
                        .try_reserve_exact(count)
                        .map_err(|_| invalid("KV sample count overflow"))?;
                    plan.ids
                        .extend((0..count).map(|i| kv::sample_id(request, i)));
                    plan.primary = count;
                }
            }
        }
        if let Some(companions) = attr(&params, "cfg_kv_request_ids")? {
            let mapping = companions.cast::<PyDict>()?;
            if !collector && !mapping.is_empty() {
                return Err(invalid(
                    "KV companions require a configured native collector",
                ));
            }
            let mut roles = mapping.keys().extract::<Vec<String>>()?;
            roles.sort_by_key(|name| match name.as_str() {
                "cfg_text" => 0,
                "cfg_img" => 1,
                _ => 2,
            });
            for role in roles {
                if !role.starts_with("cfg_")
                    || role == "cfg_branch"
                    || !role.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
                {
                    return Err(invalid("invalid native CFG cache role"));
                }
                let name = required(mapping, &role)?.extract::<String>()?;
                if name.is_empty() || plan.ids.contains(&name) {
                    return Err(invalid("empty or duplicate CFG companion KV request ID"));
                }
                plan.ids.push(name);
                plan.roles.push(role);
            }
        }
        Ok(plan)
    }
}

#[derive(Clone)]
pub(super) struct Batch<'py> {
    pub entries: Vec<Packet<'py>>,
    pub primary: usize,
    pub roles: Vec<String>,
    pub active: Option<String>,
    pub bytes: usize,
}

fn pair<'py>(packet: Packet<'py>) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyDict>)> {
    let py = packet.metadata.py();
    let cache = namespace(py)?;
    for (name, slots) in packet::NAMES.into_iter().zip(packet.layers) {
        cache.setattr(name, PyList::new(py, slots)?)?;
    }
    Ok((cache, packet.metadata))
}

fn assign(
    owner: &Bound<'_, PyAny>,
    cache: &Bound<'_, PyAny>,
    meta: &Bound<'_, PyAny>,
) -> PyResult<()> {
    owner.setattr("past_key_values", cache)?;
    owner.setattr("kv_metadata", meta)
}

pub(super) fn apply_single(req: &Bound<'_, PyAny>, data: &Bound<'_, PyDict>) -> PyResult<()> {
    let packet = Packet::read(data)?;
    if id(req)?.is_some_and(|id| id != packet.request) {
        return Err(invalid("KV application request ID mismatch"));
    }
    let request = packet.request.clone();
    let batch = Batch {
        entries: vec![packet],
        primary: 1,
        roles: Vec::new(),
        active: None,
        bytes: 0,
    };
    batch
        .install(req)
        .map(Attachment::commit)
        .map_err(|e| terminal(req.py(), &request, e))
}

/// Keep the old request fields alive until every participant accepts the
/// application. A peer failure restores the original request, including
/// attributes that were absent before this receive.
pub(super) struct Attachment<'py> {
    fields: Vec<(Bound<'py, PyAny>, String, Option<Bound<'py, PyAny>>)>,
    committed: bool,
}

impl<'py> Attachment<'py> {
    fn remember(&mut self, object: &Bound<'py, PyAny>, name: &str) -> PyResult<()> {
        let old = match object.getattr(name) {
            Ok(v) => Some(v),
            Err(e) if e.is_instance_of::<pyo3::exceptions::PyAttributeError>(object.py()) => None,
            Err(e) => return Err(e),
        };
        self.fields.push((object.clone(), name.to_owned(), old));
        Ok(())
    }
    pub fn commit(mut self) {
        self.committed = true;
    }
}

impl Drop for Attachment<'_> {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        for (owner, name, prior) in self.fields.drain(..).rev() {
            let _ = if let Some(v) = prior {
                owner.setattr(name, v)
            } else {
                owner.delattr(name)
            };
        }
    }
}

impl<'py> Batch<'py> {
    pub fn install(self, req: &Bound<'py, PyAny>) -> PyResult<Attachment<'py>> {
        let mut saved = Attachment {
            fields: Vec::new(),
            committed: true,
        };
        for field in ["past_key_values", "kv_metadata"] {
            saved.remember(req, field)?;
        }
        if let Some(params) = attr(req, "sampling_params")? {
            for field in ["past_key_values", "kv_metadata"] {
                saved.remember(&params, field)?;
            }
            if self.active.is_some() {
                for field in [
                    "cfg_branch_past_key_values",
                    "cfg_branch_kv_metadata",
                    "cfg_active_branch",
                    "cfg_branch_roles",
                ] {
                    saved.remember(&params, field)?;
                }
            }
            for role in &self.roles {
                for suffix in ["past_key_values", "kv_metadata"] {
                    saved.remember(&params, &format!("{role}_{suffix}"))?;
                }
            }
        }
        saved.committed = false;
        self.apply(req)?;
        Ok(saved)
    }
    pub fn verify(&self, plan: &Plan, cfg_rank: usize, cfg_size: usize) -> PyResult<()> {
        if self.primary != plan.primary || self.roles != plan.roles {
            return Err(invalid("KV collective sample or role plan mismatch"));
        }
        let selected = cfg_size > 1 && !plan.roles.is_empty();
        let mut expected = plan.ids[..plan.primary].iter().collect::<Vec<_>>();
        let active = if selected && cfg_rank > 0 {
            let index = cfg_rank - 1;
            expected.push(
                plan.ids
                    .get(plan.primary + index)
                    .ok_or_else(|| invalid("missing assigned KV role"))?,
            );
            Some(plan.roles[index].as_str())
        } else if selected {
            Some("")
        } else {
            expected.extend(&plan.ids[plan.primary..]);
            None
        };
        if self.active.as_deref() != active || self.entries.iter().map(|p| &p.request).ne(expected)
        {
            return Err(invalid(
                "KV collective delivered the wrong branch or request",
            ));
        }
        Ok(())
    }

    pub fn receipt(batch: Option<Self>) -> PyResult<Receipt> {
        let Some(mut batch) = batch else {
            return Ok((None, 0));
        };
        if batch.entries.len() != 1 {
            return Err(failed("expected a single KV result"));
        }
        let packet = batch.entries.remove(0);
        let py = packet.metadata.py();
        let id = packet.request.clone();
        Ok((
            Some(
                packet
                    .into_dict()
                    .map_err(|e| terminal(py, &id, e))?
                    .unbind(),
            ),
            batch.bytes,
        ))
    }

    pub fn apply(self, req: &Bound<'_, PyAny>) -> PyResult<()> {
        let py = req.py();
        let params = attr(req, "sampling_params")?;
        let mut entries = self.entries.into_iter();
        let (cache, meta) = if self.primary == 1 {
            let (value, meta) = pair(
                entries
                    .next()
                    .ok_or_else(|| invalid("missing primary KV"))?,
            )?;
            (value, meta.into_any())
        } else {
            let caches = PyList::empty(py);
            let metadata = PyList::empty(py);
            for _ in 0..self.primary {
                let (value, meta) =
                    pair(entries.next().ok_or_else(|| invalid("missing sample KV"))?)?;
                caches.append(value)?;
                metadata.append(meta)?;
            }
            (caches.into_any(), metadata.into_any())
        };
        assign(req, &cache, &meta)?;
        if let Some(params) = params {
            assign(&params, &cache, &meta)?;
            if !self.roles.is_empty() && self.active.is_some() {
                params.setattr("cfg_branch_roles", &self.roles)?;
                let role = self.active.as_deref().filter(|s| !s.is_empty());
                params.setattr("cfg_active_branch", role)?;
                if let Some(role) = role {
                    let (cache, meta) = pair(
                        entries
                            .next()
                            .ok_or_else(|| invalid("missing assigned CFG branch"))?,
                    )?;
                    let kv = PyDict::new(py);
                    let md = PyDict::new(py);
                    kv.set_item(role, &cache)?;
                    md.set_item(role, &meta)?;
                    params.setattr("cfg_branch_past_key_values", kv)?;
                    params.setattr("cfg_branch_kv_metadata", md)?;
                    params.setattr(format!("{role}_past_key_values"), cache)?;
                    params.setattr(format!("{role}_kv_metadata"), meta)?;
                }
            } else {
                for role in &self.roles {
                    let (cache, meta) = pair(
                        entries
                            .next()
                            .ok_or_else(|| invalid("missing CFG companion KV"))?,
                    )?;
                    params.setattr(format!("{role}_past_key_values"), cache)?;
                    params.setattr(format!("{role}_kv_metadata"), meta)?;
                }
            }
        }
        if entries.next().is_some() {
            return Err(invalid("unexpected KV cache entries"));
        }
        Ok(())
    }
}

impl Session {
    fn local<'py>(
        &self,
        req: &Bound<'py, PyAny>,
        plan: &Plan,
        device: Option<&Bound<'py, PyAny>>,
        end: Duration,
    ) -> PyResult<Option<Batch<'py>>> {
        let py = req.py();
        plan.check_tag(req)?;
        if plan.ids.len() == 1 {
            if let Some((Some(data), bytes)) = self.consume(py, &plan.ids[0], Some(end), device)? {
                return Ok(Some(Batch {
                    entries: vec![Packet::read(data.bind(py))?],
                    primary: 1,
                    roles: vec![],
                    active: None,
                    bytes,
                }));
            }
        }
        if let Some(claim) = &plan.admission {
            plan.check_tag(req)?;
            return self.fetch(py, plan, device, claim.address.clone(), end, None);
        }
        let sender = attr(req, "kv_sender_info")?
            .map(|v| v.cast_into::<PyDict>())
            .transpose()?;
        let address = self.address(sender.as_ref())?;
        self.fetch(py, plan, device, address, end, None)
    }

    pub(super) fn receive<'py>(
        &self,
        req: &Bound<'py, PyAny>,
        collector: Option<&Bound<'py, PyAny>>,
        device: Option<&Bound<'py, PyAny>>,
        multi: bool,
        distributed: bool,
    ) -> PyResult<bool> {
        if !self.cfg.recv {
            return Ok(false);
        }
        let py = req.py();
        let _turn = distributed.then(|| self.collective(py));
        let identity = id(req);
        let request = identity
            .as_ref()
            .ok()
            .and_then(|id| id.as_deref())
            .unwrap_or_default();
        let prepared = (|| {
            let missing = identity.as_ref().map_err(|e| e.clone_ref(py))?.is_none();
            if self.binding.is_some() && (missing || !multi || !distributed) {
                return Err(invalid(
                    "activated KV transfer requires its full distributed request",
                ));
            }
            if missing
                || (dummy(request)
                    && (self.binding.is_none() || attr(req, "stage_payload_receipt")?.is_none()))
            {
                return Ok(None);
            }
            let read_plan = || {
                if settings::bagel(collector)? && !self.cfg.collector {
                    return Err(invalid("KV collector was not configured at stage startup"));
                }
                if multi {
                    Plan::read(req, request, self.cfg.collector)
                } else {
                    Plan::single(request)
                }
            };
            let (mut flight, plan) = if let Some(binding) = &self.binding {
                let mut plan = read_plan()?;
                plan.authorize(req, binding)?;
                (self.begin_owned(&plan.request, Some(request))?, plan)
            } else {
                // Direct managers reserve the logical ID before reading
                // aliases. A bound route reserves the verified generation.
                let flight = self.begin(request)?;
                flight.check()?;
                (flight, read_plan()?)
            };
            flight.bind(&plan.ids)?;
            flight.admit_store(&plan)?;
            flight.check()?;
            let mut end = deadline(self.cfg.timeout)?;
            if let Some(expiry) = plan.admission.as_ref().and_then(|a| a.expires.get()) {
                end = end.min(expiry);
            }
            Ok(Some((flight, plan, end)))
        })();
        if distributed {
            let local = prepared
                .as_ref()
                .map(|p| p.as_ref().map(|(_, plan, _)| plan))
                .map_err(|e| e.clone_ref(py));
            self.groups
                .admit(py, self.cfg.topo, local)
                .map_err(|e| terminal(py, request, e))?;
        }
        let Some((mut flight, plan, end)) = prepared.map_err(|e| terminal(py, request, e))? else {
            return Ok(false);
        };
        let result = if distributed && !self.groups.reader(self.cfg.topo) {
            Ok(None)
        } else {
            flight
                .check()
                .and_then(|()| self.local(req, &plan, device, end))
        };
        if matches!(result, Ok(None)) {
            // A required prefix must still fail this forward. Only a
            // proven empty read can be tried again on the same ticket.
            flight.store_miss();
        }
        let applied = if distributed {
            self.groups
                .distribute(req, self.cfg.topo, &flight, &plan, result, device)
        } else {
            result.and_then(|batch| {
                flight.check()?;
                if let Some(batch) = batch {
                    let saved = batch.install(req)?;
                    flight.check()?;
                    saved.commit();
                    Ok(true)
                } else {
                    Ok(false)
                }
            })
        };
        if applied.is_ok() {
            flight.settle();
        }
        applied.map_err(|error| terminal(py, request, error))
    }
}
