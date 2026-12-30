// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Gathered output publication. No output dictionary changes until the
//! entire participant set has validated the leader's receipts.
use super::*;

struct Row<'py> {
    slot: usize,
    request: Bound<'py, PyAny>,
    owner: Bound<'py, PyAny>,
    id: String,
    wire: String,
    output: Option<Bound<'py, PyDict>>,
    key: String,
    custom: Option<Bound<'py, PyDict>>,
    payload: Option<Bound<'py, PyDict>>,
}

impl Row<'_> {
    // Provider I/O and control exchange both release the GIL. The receipt
    // belongs to the exact request, output and data selected at admission.
    fn verify(&self, requests: &Bound<'_, PyList>, outputs: &Bound<'_, PyList>) -> PyResult<()> {
        if !requests.get_item(self.slot)?.is(&self.request)
            || !outputs.get_item(self.slot)?.is(&self.owner)
            || request_id(&self.request)? != self.id
            || wire_id(&self.request, &self.id)? != self.wire
        {
            return Err(invalid("diffusion request/output replaced during send"));
        }
        let live = attr(&self.owner, "custom_output")?;
        match (&self.custom, &self.output, live) {
            (Some(custom), Some(output), Some(current))
                if current.is(custom)
                    && self.owner.getattr("__dict__")?.is(output)
                    && !custom.contains(HANDLE)?
                    && !custom.contains(MARKER)?
                    && attr(&self.owner, "stage_payload_receipt")?.is_none() =>
            {
                if let Some(payload) = &self.payload {
                    for (name, value) in payload.iter() {
                        if custom.get_item(name)?.is_none_or(|v| !v.is(&value)) {
                            return Err(invalid("diffusion payload replaced during send"));
                        }
                    }
                }
                Ok(())
            }
            (None, None, None) => Ok(()),
            _ => Err(invalid("diffusion output changed during send")),
        }
    }
}

struct Decision<'py> {
    changes: Vec<Change<'py>>,
    fingerprint: String,
    committed: u64,
    rejected: u64,
}

struct Outbound<'a, 'py> {
    stage: &'a StageTransfer,
    py: Python<'py>,
    ticket: Reservation<'a>,
    rows: Vec<Row<'py>>,
    published: Vec<(String, String)>,
}

impl Drop for Outbound<'_, '_> {
    fn drop(&mut self) {
        for (base, key) in self.published.drain(..) {
            // A failed post-publication vote invalidates every receipt.
            // Reclaim only a definite, still-owned SHM publication. Keep
            // the fence for SDK stores that cannot retract by generation.
            let retired = self
                .stage
                .owner
                .endpoint()
                .and_then(|ep| ep.cleanup(self.py, &key))
                .unwrap_or(false);
            if !retired {
                self.stage
                    .owner
                    .state
                    .lock()
                    .unwrap()
                    .stage
                    .uncertain
                    .insert(base, key);
            }
        }
    }
}

impl StageTransfer {
    fn prepare<'a, 'py>(
        &'a self,
        py: Python<'py>,
        requests: &Bound<'py, PyList>,
        outputs: &Bound<'py, PyList>,
    ) -> PyResult<Outbound<'a, 'py>> {
        if requests.len() != outputs.len() {
            return Err(invalid("diffusion request/output length mismatch"));
        }
        let mut rows = Vec::new();
        let mut keys = HashSet::new();
        let mut buffers = HashSet::new();
        for (slot, (request, output)) in requests.iter().zip(outputs.iter()).enumerate() {
            let id = request_id(&request)?;
            if request::dummy(&id) {
                continue;
            }
            // A successful receive clears its binding at commit. A
            // terminal or outstanding receipt cannot authorize a send.
            if attr(&request, "stage_payload_receipt")?.is_some()
                || attr(&request, "_stage_payload_tag")?.is_some()
            {
                return Err(failed("diffusion stage input has not committed"));
            }
            // A yielded run returns self-contained values to the caller.
            // Exclude the row on every rank before the admission vote.
            if attr(&request, "return_stage_payload")?
                .map(|v| v.extract::<bool>())
                .transpose()?
                .unwrap_or(false)
            {
                continue;
            }
            let key = key(&request, &id, self.stage)?;
            if !keys.insert(key.clone()) {
                return Err(invalid("duplicate diffusion publication key"));
            }
            if self
                .owner
                .state
                .lock()
                .unwrap()
                .stage
                .uncertain
                .contains_key(&key)
            {
                return Err(failed(
                    "previous diffusion publication has uncertain ownership",
                ));
            }
            let custom = attr(&output, "custom_output")?
                .map(|v| v.cast_into::<PyDict>())
                .transpose()?;
            let payload = PyDict::new(py);
            if let Some(custom) = &custom {
                if !buffers.insert(custom.as_ptr()) {
                    return Err(invalid("duplicate diffusion output dictionary"));
                }
                if custom.contains(HANDLE)?
                    || custom.contains(MARKER)?
                    || attr(&output, "stage_payload_receipt")?.is_some()
                {
                    return Err(invalid("output already contains a stage handle"));
                }
                if self.leader() {
                    for name in &self.outputs {
                        if let Some(value) = custom.get_item(name)?.filter(|v| !v.is_none()) {
                            payload.set_item(name, value)?;
                        }
                    }
                }
            }
            rows.push(Row {
                slot,
                wire: wire_id(&request, &id)?,
                output: if custom.is_some() {
                    Some(output.getattr("__dict__")?.cast_into::<PyDict>()?)
                } else {
                    None
                },
                id,
                request,
                owner: output,
                key,
                custom,
                payload: (!payload.is_empty()).then_some(payload),
            });
        }
        let ticket = self.reserve(rows.iter().map(|r| r.id.clone()).collect(), None)?;
        Ok(Outbound {
            stage: self,
            py,
            ticket,
            rows,
            published: vec![],
        })
    }

    pub(super) fn publish<'py>(
        &self,
        py: Python<'py>,
        requests: &Bound<'py, PyList>,
        outputs: &Bound<'py, PyList>,
    ) -> PyResult<()> {
        let mut batch = self.vote(
            py,
            "stage send admission",
            self.prepare(py, requests, outputs),
            |batch| {
                let mut fields = vec![format!(
                    "{} {:?} {:?}",
                    self.stage, self.target, self.outputs
                )];
                for row in &batch.rows {
                    fields.extend([row.id.clone(), row.key.clone()]);
                }
                fields
            },
        )?;
        if batch.rows.is_empty() {
            return Ok(());
        }
        let packet = batch.exchange();
        let prepared = packet.and_then(|packet| batch.prepare_commit(packet, requests, outputs));
        let decision = self.vote(py, "stage send receipts", prepared, |pending| {
            vec![pending.fingerprint.clone()]
        })?;
        // The grid now owns the publication. Even an allocation failure
        // on a local worker must never retract a peer's committed object.
        batch.published.clear();
        batch.ticket.commit();
        self.install(decision.changes)?;
        let committed = decision.committed;
        let rejected = decision.rejected;
        let mut tally = self.tally.lock().unwrap();
        tally.committed += committed;
        tally.rejected += rejected;
        Ok(())
    }
}

impl<'py> Outbound<'_, 'py> {
    fn send(&mut self) -> PyResult<Bound<'py, PyDict>> {
        let endpoint = self.stage.owner.endpoint()?;
        let from = self.stage.stage.to_string();
        let to = self
            .stage
            .target
            .ok_or_else(|| invalid("missing diffusion target"))?
            .to_string();
        let handles = PyDict::new(self.py);
        let receipts = PyDict::new(self.py);
        let mut rejected = 0u64;
        for row in &self.rows {
            let Some(payload) = &row.payload else {
                continue;
            };
            self.ticket.check()?;
            let (key, publication) = receipt::publication(&row.key)?;
            let put = endpoint.put_strict(self.py, &from, &to, &key, payload);
            let (ok, size, metadata) = match put {
                Ok(put) => put,
                Err(e) => {
                    self.stage.tally.lock().unwrap().uncertain += 1;
                    self.stage
                        .owner
                        .state
                        .lock()
                        .unwrap()
                        .stage
                        .uncertain
                        .insert(row.key.clone(), key);
                    if interrupt(self.py, &e) {
                        return Err(e);
                    }
                    let error = failed(format!("uncertain diffusion publication: {e}"));
                    error.set_cause(self.py, Some(e));
                    return Err(error);
                }
            };
            if !ok {
                receipts.set_item(
                    &row.id,
                    self.stage.issue(
                        self.py,
                        &row.wire,
                        &row.key,
                        names(&payload.keys())?,
                        publication,
                        None,
                    )?,
                )?;
                rejected += 1;
                continue;
            }
            self.published.push((row.key.clone(), key.clone()));
            let handle = PyDict::new(self.py);
            handle.set_item("key", key)?;
            handle.set_item("from_stage", &from)?;
            handle.set_item("to_stage", &to)?;
            handle.set_item("size_bytes", size)?;
            handle.set_item("metadata", metadata)?;
            handle.set_item("payload_keys", payload.keys())?;
            let receipt = self.stage.issue(
                self.py,
                &row.wire,
                &row.key,
                names(&payload.keys())?,
                publication,
                Some(&handle),
            )?;
            handle.set_item(MARKER, receipt::marker(&receipt)?)?;
            receipts.set_item(&row.id, receipt)?;
            handles.set_item(&row.id, handle)?;
        }
        let packet = PyDict::new(self.py);
        packet.set_item("handles", handles)?;
        packet.set_item("receipts", receipts)?;
        packet.set_item("rejected", rejected)?;
        Ok(packet)
    }

    fn exchange(&mut self) -> PyResult<Bound<'py, PyDict>> {
        let world = &self.stage.owner.groups.world;
        let py = self.py;
        self.ticket.arm();
        if world.size == 1 {
            return self.send();
        }
        let group = world.handle(py)?;
        if self.stage.leader() {
            let local = self.send();
            // An unsuccessful leader still completes the control round.
            let packet = local
                .as_ref()
                .map(|p| p.as_any().clone())
                .unwrap_or_else(|_| py.None().into_bound(py));
            group.call_method1("broadcast_object", (packet, 0))?;
            local
        } else {
            let packet = group.call_method1("broadcast_object", (py.None(), 0))?;
            if packet.is_none() {
                return Err(failed("diffusion stage leader failed to publish"));
            }
            Ok(packet.cast_into::<PyDict>()?)
        }
    }

    fn prepare_commit(
        &self,
        packet: Bound<'py, PyDict>,
        requests: &Bound<'py, PyList>,
        outputs: &Bound<'py, PyList>,
    ) -> PyResult<Decision<'py>> {
        let handles = required(&packet, "handles")?.cast_into::<PyDict>()?;
        let rejected = required(&packet, "rejected")?.extract::<u64>()?;
        let receipts = required(&packet, "receipts")?.cast_into::<PyDict>()?;
        if rejected > self.rows.len().saturating_sub(handles.len()) as u64
            || receipts.len() != rejected as usize + handles.len()
        {
            return Err(invalid("invalid stage receipt counts"));
        }
        let to = self.stage.target.ok_or_else(|| invalid("missing target"))?;
        let mut changes = Vec::with_capacity(self.rows.len());
        let mut seen = 0;
        let mut committed = 0;
        for row in &self.rows {
            let Some(raw) = receipts.get_item(&row.id)? else {
                if row.payload.is_some() {
                    return Err(invalid("missing stage receipt"));
                }
                continue;
            };
            seen += 1;
            let handle = handles
                .get_item(&row.id)?
                .map(|value| value.cast_into::<PyDict>())
                .transpose()?;
            let record = self.stage.verify_delivery(
                &raw,
                &row.wire,
                &row.key,
                self.stage.stage,
                to,
                handle.as_ref(),
            )?;
            if record
                .fields
                .iter()
                .any(|s| !self.stage.outputs.contains(s))
            {
                return Err(invalid("receipt contains undeclared output"));
            }
            committed += usize::from(handle.is_some());
            if let (Some(output), Some(original)) = (&row.output, &row.custom) {
                let custom = original.copy()?;
                if let Some(handle) = handle {
                    custom.set_item(HANDLE, handle.copy()?)?;
                    for name in record.fields {
                        if custom.contains(&name)? {
                            custom.del_item(name)?;
                        }
                    }
                } else {
                    custom.set_item(MARKER, receipt::marker(&raw)?)?;
                }
                let values = PyDict::new(self.py);
                values.set_item("stage_payload_receipt", raw)?;
                values.set_item("custom_output", custom)?;
                changes.push(Change {
                    owner: output.clone(),
                    values,
                });
            }
        }
        if seen != receipts.len() || committed != handles.len() {
            return Err(invalid("unknown diffusion receipt"));
        }
        let fingerprint = digest(&packet)?;
        for row in &self.rows {
            row.verify(requests, outputs)?;
        }
        self.ticket.begin_vote()?;
        Ok(Decision {
            changes,
            fingerprint,
            committed: committed as u64,
            rejected,
        })
    }
}
