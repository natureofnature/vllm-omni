// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Sender-side model handoff. A bound request uses the producer's internal
//! admission. Standalone sessions keep their caller-supplied global IDs.
use super::*;

fn resolve(request: &str, sources: Option<&Bound<'_, PyTuple>>) -> PyResult<String> {
    let Some(sources) = sources else {
        return Ok(request.to_owned());
    };
    if sources.len() != 2 {
        return Err(invalid("invalid KV request ID sources"));
    }
    let Some(index) = sources.get_item(0)?.cast::<PyDict>()?.get_item(request)? else {
        return Ok(request.to_owned());
    };
    let row = sources.get_item(1)?.get_item(index)?;
    let Some(mut id) = row.cast::<PyDict>()?.get_item("global_request_id")? else {
        return Ok(request.to_owned());
    };
    if let Ok(items) = id.cast::<PyList>() {
        if items.is_empty() {
            return Ok(request.to_owned());
        }
        id = items.get_item(0)?;
    }
    if !id.is_truthy()? {
        return Ok(request.to_owned());
    }
    if let Ok(bytes) = id.cast::<PyBytes>() {
        return Ok(std::str::from_utf8(bytes.as_bytes())?.to_owned());
    }
    id.str()?.extract()
}

fn complete_reads(caches: &Bound<'_, PyAny>) -> PyResult<()> {
    let py = caches.py();
    let mut devices = HashSet::new();
    for layer in caches.try_iter()? {
        let layer = layer?;
        let parts = if layer.is_instance_of::<PyTuple>() || layer.is_instance_of::<PyList>() {
            layer.try_iter()?.collect::<PyResult<Vec<_>>>()?
        } else {
            vec![layer]
        };
        for tensor in parts {
            if let Some(device) = attr(&tensor, "device")? {
                if !device.getattr("type")?.eq("cpu")? && devices.insert(device.str()?.to_string())
                {
                    py.import("torch")?
                        .getattr("accelerator")?
                        .call_method1("current_stream", (device,))?
                        .call_method0("synchronize")?;
                }
            }
        }
    }
    Ok(())
}

pub(super) type Outcomes = (Vec<String>, HashMap<String, String>);
type RankReport = (Option<String>, HashMap<String, (String, Option<String>)>);
type SendReport = (Option<String>, HashMap<String, String>);

struct Row {
    local: String,
    wire: String,
    published: Vec<CachePublication>,
    attempted: bool,
    error: Option<String>,
    admission: Option<outbox::Token>,
}

impl Row {
    fn new(
        session: &Session,
        id: String,
        finished: &Bound<'_, PyDict>,
        sources: Option<&Bound<'_, PyTuple>>,
    ) -> Self {
        let prepare = || -> PyResult<_> {
            if let Some(binding) = &session.binding {
                let row = required(finished, &id)?.cast_into::<PyDict>()?;
                let stream = required(&row, "_native_kv_stream")?.extract::<String>()?;
                let wire = binding.wire(&id, &stream)?;
                Ok((wire, Some(session.start_send(&id, stream)?)))
            } else {
                Ok((resolve(&id, sources)?, None))
            }
        };
        let (wire, admission, error) = match prepare() {
            Ok((wire, token)) => (wire, token, None),
            Err(e) => (id.clone(), None, Some(e.to_string())),
        };
        Self {
            local: id,
            wire,
            published: Vec::new(),
            attempted: false,
            error,
            admission,
        }
    }
}

fn report(rows: &[Row], error: Option<&PyErr>) -> RankReport {
    let local = rows
        .iter()
        .map(|row| (row.local.clone(), (row.wire.clone(), row.error.clone())))
        .collect();
    (error.map(|e| e.to_string()), local)
}

/// Only copy scalar outcomes over the CPU group. All ranks, including
/// a rank that could not fence its device reads, take the same round.
fn consensus(
    group: &collective::Group,
    py: Python<'_>,
    report: RankReport,
) -> PyResult<SendReport> {
    if group.size == 1 {
        return Ok((
            report.0,
            report
                .1
                .into_iter()
                .filter_map(|(id, (_, err))| err.map(|e| (id, e)))
                .collect(),
        ));
    }
    let handle = group.handle(py)?;
    if group.rank != 0 {
        handle.call_method1("send_object", (report, 0))?;
        return handle
            .call_method1("broadcast_object", (py.None(), 0))?
            .extract();
    }
    let (mut fatal, local) = report;
    let mut failures = local
        .iter()
        .filter_map(|(id, (_, v))| v.as_ref().map(|e| (id.clone(), e.clone())))
        .collect::<HashMap<_, _>>();
    for rank in 1..group.size {
        let remote = handle
            .call_method1("recv_object", (rank,))?
            .extract::<RankReport>();
        let Ok((error, remote)) = remote else {
            fatal = Some("invalid sender TP control record".to_owned());
            continue;
        };
        if let Some(e) = error {
            fatal = Some(e)
        }
        if remote.len() != local.len() || !remote.keys().all(|k| local.contains_key(k)) {
            fatal = Some("inconsistent sender TP request sets".to_owned());
            continue;
        }
        for (id, (wire, error)) in remote {
            if wire != local[&id].0 {
                failures.insert(id, "inconsistent sender TP wire identity".to_owned());
            } else if let Some(e) = error {
                failures.entry(id).or_insert(e);
            }
        }
    }
    let verdict = (fatal, failures);
    handle.call_method1("broadcast_object", (verdict.clone(), 0))?;
    Ok(verdict)
}

struct Sending<'a>(&'a Session);

impl Drop for Sending<'_> {
    fn drop(&mut self) {
        self.0.state.lock().unwrap().sending = false;
        self.0.changed.notify_all();
    }
}

impl Session {
    fn packets<'py>(
        &self,
        row: &Row,
        finished: &Bound<'py, PyDict>,
        caches: &Bound<'py, PyAny>,
        block_size: usize,
        cache_dtype: &str,
    ) -> PyResult<Vec<(String, Bound<'py, PyAny>)>> {
        if !self.cfg.send {
            return Err(invalid("KV sender disabled"));
        }
        let (from, to) = self.cfg.edge()?;
        let data = required(finished, &row.local)?.cast_into::<PyDict>()?;
        let blocks = required(&data, "block_ids")?.extract::<Vec<i64>>()?;
        if blocks.is_empty() {
            return Err(invalid("empty KV block list"));
        }
        let len = required(&data, "seq_len")?.extract()?;
        let extra = data
            .get_item("custom_metadata")?
            .filter(|v| !v.is_none())
            .map(|d| d.cast_into::<PyDict>())
            .transpose()?;
        let payload = packet::extract(
            row.wire.clone(),
            blocks,
            len,
            caches,
            block_size,
            cache_dtype,
            extra.as_ref(),
        )?
        .ok_or_else(|| invalid("no nonempty KV layers for request"))?;
        let keys = self
            .cfg
            .topo
            .send_keys(&row.wire, &from, &to)
            .map_err(invalid)?;
        let raw = self.endpoint()?.owns_kv_tensors();
        let mut packets = Vec::with_capacity(keys.len());
        for (key, rank) in keys {
            let shard = payload.for_target(self.cfg.topo, rank)?;
            #[cfg(feature = "control-zmq")]
            if let Some(pair) = self.endpoint()?.cache_pair() {
                pair.validate(&shard.layers, &shard.metadata)?;
            }
            let frame = if raw {
                wire::encode_owned(shard)?
            } else {
                wire::encode(shard)?.into_any()
            };
            packets.push((key, frame));
        }
        Ok(packets)
    }

    fn publish(
        &self,
        py: Python<'_>,
        key: &str,
        frame: &Bound<'_, PyAny>,
        token: Option<&outbox::Token>,
    ) -> PyResult<CachePublication> {
        if let Some(link) = self.store_link() {
            let token = token.ok_or_else(|| invalid("missing Store cache owner"))?;
            let end = link.end()?;
            let bytes = store::frame(
                frame.cast::<PyBytes>()?,
                key,
                end,
                link.profile.limits.max_bytes,
            )?;
            self.check()?;
            if !self.send_live(token, None) {
                return Err(failed("Store cache owner retired"));
            }
            self.state
                .lock()
                .unwrap()
                .store
                .write(link, &token.stream, bytes.as_bytes().len())?;
            let result = self.endpoint()?.publish_store_frame(
                py,
                key,
                bytes.unbind(),
                &token.generation,
                end,
            );
            let mut state = self.state.lock().unwrap();
            state.store.finish_write(&token.stream, result.is_ok());
            result?;
            state.sent += 1;
            return Ok(CachePublication::Retained);
        }
        let (from, to) = self.cfg.edge()?;
        for attempt in 0..3 {
            self.check()?;
            if token.is_some_and(|t| !self.send_live(t, None)) {
                return Err(failed("KV source admission was retired"));
            }
            // An exception may follow publication. Retry only an explicit
            // negative receipt, which the provider guarantees is definite.
            // check_stream validated the fixed-width parent UUID and any CFG
            // suffix. Standalone sessions have no bound parent registration.
            let parent = token.map_or(key, |t| &t.stream[..32]);
            if let Some(publication) = self
                .endpoint()?
                .publish_cache(py, &from, &to, key, parent, frame)?
            {
                self.state.lock().unwrap().sent += 1;
                return Ok(publication);
            }
            if attempt < 2 {
                py.detach(|| std::thread::sleep(Duration::from_millis(100 << attempt)))
            }
        }
        Err(failed(format!("KV publication rejected for {key}")))
    }

    fn retire(&self, py: Python<'_>, rows: &[Row], failures: Option<&HashMap<String, String>>) {
        let mut rollback = Vec::new();
        for row in rows {
            if failures.is_some_and(|failed| !failed.contains_key(&row.local)) {
                continue;
            }
            if self.binding.is_none() {
                self.state
                    .lock()
                    .unwrap()
                    .failed_sends
                    .entry(row.wire.clone())
                    .or_insert_with(|| (!row.attempted).then(|| row.local.clone()));
            }
            rollback.extend(row.published.iter());
        }
        if !rollback.is_empty() {
            // Only definite puts qualify. A delayed success may no longer
            // have an outbox entry; its exact SHM receipt still owns cleanup.
            if let Some(ep) = &self.endpoint {
                let _ = ep.get().retire_cache(py, &rollback, None);
            }
        }
    }

    pub(super) fn send(
        &self,
        py: Python<'_>,
        finished: &Bound<'_, PyDict>,
        caches: &Bound<'_, PyAny>,
        block_size: usize,
        cache_dtype: &str,
        sources: PyResult<Option<&Bound<'_, PyTuple>>>,
    ) -> PyResult<Outcomes> {
        let mut rows = Vec::new();
        let mut ownership = None;
        let prepared = (|| {
            {
                let mut s = self.state.lock().unwrap();
                if s.sending {
                    return Err(failed("concurrent KV sender cohorts"));
                }
                s.sending = true;
                ownership = Some(Sending(self));
            }
            let sources = sources?;
            let local = finished.keys().extract::<Vec<String>>()?;
            let mut names = HashMap::new();
            for id in local {
                let row = Row::new(self, id, finished, sources);
                *names.entry(row.wire.clone()).or_insert(0usize) += 1;
                rows.push(row);
            }
            self.check()?;
            for row in &mut rows {
                if let Some(reason) = finished
                    .get_item(&row.local)?
                    .and_then(|data| data.cast_into::<PyDict>().ok())
                    .and_then(|data| data.get_item("_kv_metadata_error").ok().flatten())
                {
                    row.error = Some(format!("KV metadata extraction failed: {}", reason.str()?));
                }
                if names[&row.wire] != 1 {
                    row.error = Some("duplicate global KV request ID".to_owned())
                }
                if self
                    .state
                    .lock()
                    .unwrap()
                    .failed_sends
                    .contains_key(&row.wire)
                {
                    row.error = Some("failed KV publication requires a fresh wire ID".to_owned())
                }
            }
            Ok::<_, PyErr>(())
        })();
        // Every TP rank enters in scheduler order, including explicitly
        // empty submissions. Reject mismatched sets before any publication.
        if self.groups.tp.size > 1 {
            let (fatal, mut failures) =
                consensus(&self.groups.tp, py, report(&rows, prepared.as_ref().err()))?;
            if let Some(reason) = fatal {
                return Err(failed(format!(
                    "fatal KV sender admission failure: {reason}"
                )));
            }
            for row in &mut rows {
                row.error = failures.remove(&row.local);
            }
        }
        prepared?;
        if rows.is_empty() {
            return Ok(Outcomes::default());
        }
        let published = (|| {
            // Vote one prefix at a time on paired TP, so staging the next
            // one never requires retaining a full scheduler batch of frames.
            // Admission compared sets. Rank-local insertion order may differ.
            let order = self.cfg.tp_pair.then(|| {
                let mut order: Vec<_> = (0..rows.len()).collect();
                order.sort_unstable_by(|&i, &j| rows[i].local.cmp(&rows[j].local));
                order
            });
            for index in 0..rows.len() {
                let row = &mut rows[order.as_ref().map_or(index, |ids| ids[index])];
                if row.error.is_some() {
                    continue;
                }
                // Complete every device read before reporting a releasable
                // block lease, even if a later layer is malformed.
                let packets = self.packets(row, finished, caches, block_size, cache_dtype);
                let fenced = if let Err(error) = &packets {
                    row.error = Some(error.to_string());
                    complete_reads(caches)
                } else {
                    Ok(())
                };
                if self.cfg.tp_pair {
                    let vote = report(std::slice::from_ref(row), fenced.as_ref().err());
                    let (fatal, mut failures) = consensus(&self.groups.tp, py, vote)?;
                    if let Some(reason) = fatal {
                        return Err(failed(format!(
                            "fatal KV sender validation failure: {reason}"
                        )));
                    }
                    row.error = failures.remove(&row.local);
                }
                fenced?;
                if row.error.is_some() {
                    continue;
                }
                for (key, frame) in packets? {
                    row.attempted = true;
                    match self.publish(py, &key, &frame, row.admission.as_ref()) {
                        Ok(publication) => row.published.push(publication),
                        Err(e) => {
                            row.error = Some(e.to_string());
                            break;
                        }
                    }
                }
            }
            for row in &mut rows {
                if row.error.is_none()
                    && row
                        .admission
                        .as_ref()
                        .is_some_and(|token| !self.send_live(token, Some(&row.published)))
                {
                    row.error = Some("KV source admission was retired".to_owned());
                }
            }
            self.check()
        })();
        let reply = consensus(&self.groups.tp, py, report(&rows, published.as_ref().err()));
        let failures = match reply {
            Ok((None, errors)) => errors,
            Ok((Some(reason), _)) => {
                self.retire(py, &rows, None);
                return Err(failed(format!("fatal KV sender failure: {reason}")));
            }
            Err(e) => {
                self.retire(py, &rows, None);
                return Err(failed(format!("fatal KV sender consensus failure: {e}")));
            }
        };
        self.retire(py, &rows, Some(&failures));
        let successes = rows
            .into_iter()
            .filter(|r| !failures.contains_key(&r.local))
            .map(|r| r.local)
            .collect();
        Ok((successes, failures))
    }
}
