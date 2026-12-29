// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Explicit sender receipts select exactly one lookup. Only an unclaimed
//! miss can continue with a complete inline payload.
use super::*;

// Original sampling options may predate an upstream request. They are
// never evidence that a producer chose inline delivery.
fn passthrough(name: &str) -> bool {
    matches!(
        name,
        "prompt"
            | "negative_prompt"
            | "height"
            | "width"
            | "num_frames"
            | "num_inference_steps"
            | "guidance_scale"
            | "guidance_scale_2"
            | "boundary_ratio"
            | "fps"
            | "seed"
            | "modalities"
            | "output_type"
            | "num_outputs_per_prompt"
            | "max_sequence_length"
    )
}

struct Inbound<'a, 'py> {
    stage: &'a StageTransfer,
    ticket: Reservation<'a>,
    prompt: Bound<'py, PyDict>,
    inline: Bound<'py, PyDict>,
    inline_only: bool,
    worker_frame: Option<Bound<'py, PyBytes>>,
    ordered: bool,
    receipt: Option<String>,
    id: String,
    wire: String,
    key: String,
    from: String,
    to: String,
    metadata: Option<Bound<'py, PyDict>>,
    manifest: Option<route::Descriptor>,
    fields: Vec<String>,
    end: Duration,
}

struct Probe<'a, 'py> {
    py: Python<'py>,
    endpoint: &'a NativeEndpoint,
    key: &'a str,
}

impl Drop for Probe<'_, '_> {
    fn drop(&mut self) {
        self.endpoint.abandon_get(self.py, self.key)
    }
}

fn on_device<'py>(
    v: &Bound<'py, PyAny>,
    device: &Bound<'py, PyAny>,
    tensor: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = v.py();
    if v.is_instance(tensor)? {
        return v.call_method1("to", (device,));
    }
    if let Ok(raw) = v.cast::<PyDict>() {
        let out = PyDict::new(py);
        for (k, value) in raw.iter() {
            out.set_item(k, on_device(&value, device, tensor)?)?;
        }
        return Ok(out.into_any());
    }
    if v.is_instance_of::<PyList>() || v.is_instance_of::<PyTuple>() {
        let moved = v
            .try_iter()?
            .map(|item| on_device(&item?, device, tensor))
            .collect::<PyResult<Vec<_>>>()?;
        if v.is_instance_of::<PyList>() {
            return Ok(PyList::new(py, moved)?.into_any());
        }
        return Ok(PyTuple::new(py, moved)?.into_any());
    }
    Ok(v.clone())
}

impl StageTransfer {
    fn plan<'a, 'py>(
        &'a self,
        req: &Bound<'py, PyAny>,
        seconds: f64,
    ) -> PyResult<Option<Inbound<'a, 'py>>> {
        self.owner.check()?;
        let id = request_id(req)?;
        if request::dummy(&id) {
            return Ok(None);
        }
        let Some(prompt) = attr(req, "prompt")?.and_then(|p| p.cast_into::<PyDict>().ok()) else {
            if !self.inputs.is_empty()
                || attr(req, "_stage_payload_tag")?.is_some()
                || attr(req, "stage_payload_receipt")?.is_some()
            {
                return Err(invalid("diffusion transfer requires a dictionary prompt"));
            }
            return Ok(None);
        };
        let handle = prompt
            .get_item(HANDLE)?
            .map(|value| value.cast_into::<PyDict>())
            .transpose()?;
        let worker = worker::verify(self, req, &id, &prompt)?;
        let ordered = worker.is_some();
        let trusted = if worker.is_none() {
            self.verify(req, &id, &prompt, handle.as_ref())?
        } else {
            None
        };
        let rejected = trusted.as_ref().is_some_and(|r| r.delivery.is_none());
        if handle.is_none() && !rejected && worker.is_none() {
            if attr(req, "_stage_payload_tag")?.is_some() {
                return Err(invalid("missing bound stage handle"));
            }
            if self.inputs.is_empty() {
                return Ok(None);
            }
        }
        let (route, worker_frame, receipt) = if let Some(input) = worker {
            (input.route, input.frame, Some(input.digest))
        } else {
            (
                self.route(req, &id, handle.as_ref(), trusted.as_ref())?,
                None,
                attr(req, "stage_payload_receipt")?
                    .map(|v| receipt::marker(&v))
                    .transpose()?,
            )
        };
        let route::Route {
            key,
            from,
            to,
            metadata,
            explicit: manifest,
        } = route;
        let fields = if self.inputs.is_empty() {
            manifest
                .as_ref()
                .and_then(|h| h.fields.clone())
                .unwrap_or_default()
        } else {
            self.inputs.clone()
        };
        let inline = match prompt.get_item("additional_information")? {
            Some(v) if !v.is_none() => v.cast::<PyDict>()?.copy()?,
            _ => PyDict::new(req.py()),
        };
        // Wan's diffusion handoff forwards inline fields on the prompt
        // itself. MiniMax H3 forwards them in additional_information.
        // Both in-tree producers omit inline data after publication.
        let mut required = false;
        let mut complete = true;
        for name in &fields {
            // A verified worker receipt authorizes exactly one complete
            // frame. Never merge caller-provided conditioning into it.
            if ordered {
                if inline.contains(name)? {
                    inline.del_item(name)?;
                }
                continue;
            }
            if let Some(record) = trusted.as_ref() {
                if rejected && record.fields.contains(name) {
                    inline.set_item(
                        name,
                        prompt
                            .get_item(name)?
                            .ok_or_else(|| invalid("missing inline field"))?,
                    )?;
                    continue;
                }
                if self.optional.contains(name) {
                    if inline.contains(name)? {
                        inline.del_item(name)?;
                    }
                    continue;
                }
            }
            let optional = self.optional.contains(name);
            required |= !optional;
            if passthrough(name) {
                complete = false;
                continue;
            }
            if inline.get_item(name)?.is_none_or(|v| v.is_none()) {
                if let Some(value) = prompt.get_item(name)?.filter(|v| !v.is_none()) {
                    inline.set_item(name, value)?;
                }
            }
            if inline.get_item(name)?.is_none_or(|v| v.is_none()) {
                complete = false;
            }
        }
        let inline_only = !ordered && (rejected || (manifest.is_none() && required && complete));
        let ticket = self.reserve(vec![id.clone()], receipt.as_ref())?;
        Ok(Some(Inbound {
            stage: self,
            ticket,
            prompt,
            inline,
            inline_only,
            worker_frame,
            ordered,
            receipt,
            wire: wire_id(req, &id)?,
            id,
            key,
            from,
            to,
            metadata,
            manifest,
            fields,
            end: deadline(duration(seconds)?)?,
        }))
    }

    pub(super) fn receive_one<'py>(
        &self,
        req: &Bound<'py, PyAny>,
        device: Option<&Bound<'py, PyAny>>,
        seconds: f64,
    ) -> PyResult<()> {
        let py = req.py();
        let planned = self.plan(req, seconds);
        let Some(mut input) = self.vote(py, "stage receive admission", planned, |p| {
            if let Some(p) = p {
                let mut optional = self.optional.iter().cloned().collect::<Vec<_>>();
                optional.sort();
                vec![
                    p.id.clone(),
                    p.from.clone(),
                    p.to.clone(),
                    p.key.clone(),
                    p.inline_only.to_string(),
                    p.receipt.clone().unwrap_or_default(),
                    p.manifest
                        .as_ref()
                        .map(|v| v.digest.clone())
                        .unwrap_or_default(),
                    format!("{:?} {:?}", self.inputs, optional),
                ]
            } else {
                vec![]
            }
        })?
        else {
            return Ok(());
        };
        if input.ordered {
            self.vote(py, "stage worker claim", input.recheck(req), |digest| {
                vec![digest.clone()]
            })?;
        }
        input.ticket.arm();
        let received = if let Some(frame) = input.worker_frame.as_ref() {
            codec::decode(py, frame.as_bytes())
                .and_then(|value| Ok(Some(value.into_bound(py).cast_into::<PyDict>()?)))
        } else if input.inline_only {
            Ok(None)
        } else {
            input.exchange(py)
        };
        let prepared = received.and_then(|payload| input.prepare_commit(py, req, payload, device));
        let (change, delivered) = self.vote(py, "stage receive receipt", prepared, |(_, d)| {
            vec![d.to_string()]
        })?;
        input.ticket.commit();
        self.install([change])?;
        let mut t = self.tally.lock().unwrap();
        if delivered {
            t.applied += 1
        } else {
            t.inline += 1
        };
        Ok(())
    }
}

impl<'py> Inbound<'_, 'py> {
    fn recheck(&self, req: &Bound<'py, PyAny>) -> PyResult<String> {
        let verified = worker::verify(self.stage, req, &self.id, &self.prompt)?
            .ok_or_else(|| invalid("missing ordered worker input"))?;
        if Some(&verified.digest) != self.receipt.as_ref()
            || verified.route.key != self.key
            || request_id(req)? != self.id
        {
            return Err(invalid("worker receipt changed while receiving"));
        }
        Ok(verified.digest)
    }

    fn poll(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let endpoint = self.stage.owner.endpoint()?;
        let _probe = Probe {
            py,
            endpoint,
            key: &self.key,
        };
        let once = self.end.is_zero();
        let deadline =
            if once && self.stage.owner.cfg.connector.as_deref() == Some("SharedMemoryConnector") {
                None
            } else {
                Some(self.end.as_secs_f64())
            };
        loop {
            self.ticket.check()?;
            if !once && monotonic()? >= self.end {
                return Ok(None);
            }
            let result = if self.ordered {
                endpoint.get_ordered_frame(py, &self.key, self.metadata.as_ref(), deadline)?
            } else {
                endpoint.get_object(
                    py,
                    &self.from,
                    &self.to,
                    &self.key,
                    self.metadata.as_ref(),
                    deadline,
                )?
            };
            if let Some((data, n)) = result {
                self.stage.tally.lock().unwrap().claimed += 1;
                if self
                    .manifest
                    .as_ref()
                    .and_then(|v| v.size)
                    .is_some_and(|size| size != n)
                {
                    return Err(invalid("stage receipt byte count mismatch"));
                }
                let payload = data.into_bound(py).cast_into::<PyDict>()?;
                self.validate(&payload)?;
                return Ok(Some(payload));
            }
            let left = self.end.saturating_sub(monotonic()?);
            if left.is_zero() {
                return Ok(None);
            }
            py.detach(|| std::thread::sleep(left.min(Duration::from_millis(50))));
        }
    }

    fn validate(&self, payload: &Bound<'_, PyDict>) -> PyResult<()> {
        if payload.is_empty() {
            return Err(invalid("empty diffusion payload after claim"));
        }
        if self.ordered {
            worker::validate_frame(payload)?;
        }
        if let Some(fields) = self.manifest.as_ref().and_then(|v| v.fields.as_ref()) {
            if fields.len() != payload.len() {
                return Err(invalid("stage receipt field set mismatch"));
            }
            for name in fields {
                if payload.get_item(name)?.is_none_or(|value| value.is_none()) {
                    return Err(invalid(format!("stage receipt field missing: {name}")));
                }
            }
        }
        Ok(())
    }

    fn prepare_commit(
        &mut self,
        py: Python<'py>,
        req: &Bound<'py, PyAny>,
        payload: Option<Bound<'py, PyDict>>,
        device: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<(Change<'py>, bool)> {
        let delivered = payload.is_some();
        if let Some(payload) = payload {
            self.validate(&payload)?;
            if self.fields.is_empty() {
                self.fields = names(&payload.keys())?;
            }
            let mut selected = false;
            for (key, value) in payload.iter() {
                let name = key.extract::<String>()?;
                if self.stage.inputs.is_empty() || self.stage.inputs.contains(&name) {
                    selected |= !value.is_none();
                    self.inline.set_item(name, value)?;
                }
            }
            if !selected {
                return Err(invalid("no requested field in claimed stage payload"));
            }
        } else if self.receipt.is_some() && !self.inline_only {
            return Err(failed(
                "generated diffusion stage receipt was not delivered",
            ));
        } else if self.manifest.is_some()
            && self
                .fields
                .iter()
                .all(|name| self.stage.optional.contains(name))
        {
            return Err(failed(
                "explicit stage handle was not delivered and has no required inline fields",
            ));
        }
        let fields = &self.fields;
        let tensor = py.import("torch")?.getattr("Tensor")?;
        for name in fields {
            if let (Some(device), Some(value)) =
                (device, self.inline.get_item(name)?.filter(|v| !v.is_none()))
            {
                self.inline
                    .set_item(name, on_device(&value, device, &tensor)?)?;
            }
            if !self.stage.optional.contains(name)
                && self.inline.get_item(name)?.is_none_or(|v| v.is_none())
            {
                return Err(failed(format!("missing required diffusion field {name}")));
            }
        }
        // The provider and tensor copies may release the GIL. Revalidate
        // ownership before the local vote becomes irrevocable.
        if !req.getattr("prompt")?.is(&self.prompt)
            || request_id(req)? != self.id
            || wire_id(req, &self.id)? != self.wire
            || attr(req, "stage_payload_receipt")?
                .map(|v| receipt::marker(&v))
                .transpose()?
                != self.receipt
        {
            return Err(invalid("diffusion stage request changed while receiving"));
        }
        if let Some(descriptor) = &self.manifest {
            if StageTransfer::_bind(&self.id, &required(&self.prompt, HANDLE)?)?
                != descriptor.digest
                || req.getattr("_stage_payload_tag")?.extract::<String>()? != descriptor.digest
            {
                return Err(invalid("diffusion handle changed while receiving"));
            }
        } else if self.ordered {
            self.recheck(req)?;
        } else if self.receipt.is_some() {
            self.stage.verify(req, &self.id, &self.prompt, None)?;
        }
        // Build both views and all marker removals before voting. Late
        // cleanup can no longer make one participant fail with KeyError.
        let owner = req.getattr("__dict__")?.cast_into::<PyDict>()?;
        if owner
            .get_item("prompt")?
            .is_none_or(|p| !p.is(&self.prompt))
        {
            return Err(invalid(
                "diffusion prompt is not a writable request attribute",
            ));
        }
        let prompt = self.prompt.copy()?;
        for name in &self.fields {
            if !passthrough(name) && prompt.contains(name)? {
                if let Some(value) = self.inline.get_item(name)? {
                    prompt.set_item(name, value)?;
                } else if self.receipt.is_some() {
                    prompt.del_item(name)?;
                }
            }
        }
        prompt.set_item("additional_information", &self.inline)?;
        let values = PyDict::new(py);
        if self.manifest.is_some() {
            prompt.del_item(HANDLE)?;
            values.set_item("_stage_payload_tag", py.None())?;
        }
        if self.receipt.is_some() {
            if prompt.contains(MARKER)? {
                prompt.del_item(MARKER)?;
            }
            values.set_item("stage_payload_receipt", py.None())?;
            values.set_item("_stage_payload_tag", py.None())?;
            if self.worker_frame.is_some() {
                values.set_item("payload_sender_info", py.None())?;
            }
        }
        values.set_item("prompt", prompt)?;
        self.ticket.begin_vote()?;
        Ok((Change { owner, values }, delivered))
    }
}

/// Use one packed uint8 tensor to avoid Python object serialization of
/// nested tensors (including tensors held in lists and tuples).
fn packet<'py>(
    py: Python<'py>,
    payload: &Option<Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let header = PyDict::new(py);
    header.set_item("delivered", payload.is_some())?;
    if let Some(data) = payload {
        let bytes = codec::encode(py, data)?;
        let torch = py.import("torch")?;
        let kw = PyDict::new(py);
        kw.set_item("dtype", torch.getattr("uint8")?)?;
        let storage = pyo3::types::PyByteArray::new(py, &bytes);
        let tensor = torch.call_method("frombuffer", (storage,), Some(&kw))?;
        header.set_item("frame", tensor)?;
    }
    Ok(header)
}

impl<'py> Inbound<'_, 'py> {
    fn exchange(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let world = &self.stage.owner.groups.world;
        if world.size == 1 {
            return self.poll(py);
        }
        let group = world.handle(py)?;
        if self.stage.leader() {
            let local = self
                .poll(py)
                .and_then(|data| Ok((packet(py, &data)?, data)));
            let header = match &local {
                Ok((packet, _)) => packet.clone(),
                Err(_) => PyDict::new(py),
            };
            group.call_method1("broadcast_tensor_dict", (header, 0))?;
            return local.map(|(_, data)| data);
        }
        let header = group
            .call_method1("broadcast_tensor_dict", (py.None(), 0))?
            .cast_into::<PyDict>()?;
        let Some(delivered) = header.get_item("delivered")? else {
            return Err(failed("diffusion stage leader failed to receive"));
        };
        if !delivered.extract::<bool>()? {
            return Ok(None);
        }
        let bytes = required(&header, "frame")?.call_method0("numpy")?;
        let data = codec::decode_payload(py, &bytes)?;
        Ok(Some(data.into_bound(py).cast_into::<PyDict>()?))
    }
}
