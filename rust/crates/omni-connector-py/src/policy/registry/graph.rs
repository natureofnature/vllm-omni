// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Resolve the local roles from declared peers. Only physical worker links
//! use the adjacent-stage SHM key convention. An engine bridge names both
//! modes and its actual source independently of the local stage index.

use super::*;

#[derive(FromPyObject, serde::Serialize)]
#[pyo3(from_item_all)]
pub(super) struct Node {
    pub stage: u32,
    pub model_stage: String,
    pub worker_type: String,
    pub async_chunk: bool,
    pub session: String,
    pub sources: Vec<u32>,
    pub input: Option<String>,
    pub processor: Option<String>,
    pub multimodal: bool,
    pub full: bool,
    pub downstream: bool,
}

impl Node {
    fn role(&self) -> (&str, &str) {
        (&self.model_stage, &self.worker_type)
    }

    pub(super) fn accepts(&self, source: &Node, edge: &Edge) -> bool {
        let worker = edge.worker();
        if source.role() != edge.from
            || matches!(source.role(), ASR | JOY) && !source.multimodal
            || self.role() != edge.to
            || !edge.compatible_talker(self.processor.as_deref())
            || source.async_chunk != edge.mode.streaming()
            || self.async_chunk != edge.target_mode().streaming()
            || source.processor.as_deref() != worker.map(|b| b.path)
            || self.input.as_deref() != edge.input().map(|hook| hook.path)
            || (source.stage == 0 && !edge.can_start)
            || (!self.downstream && !edge.can_end)
            || (!self.async_chunk && self.full != worker.is_some())
        {
            return false;
        }
        match &edge.carrier {
            Carrier::Worker(_) => self.stage - source.stage == 1,
            Carrier::Engine {
                distance,
                multimodal,
                ..
            } => {
                self.stage - source.stage == *distance
                    && *multimodal == self.multimodal
                    && !self.full
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Link {
    pub source: u32,
    pub target: u32,
    pub edge: &'static Edge,
}

impl Link {
    fn report<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        let e = self.edge;
        out.set_item("source", self.source)?;
        out.set_item("target", self.target)?;
        out.set_item("from", e.from.0)?;
        out.set_item("to", e.to.0)?;
        out.set_item("source_streaming", e.mode.streaming())?;
        out.set_item("target_streaming", e.target_mode().streaming())?;
        out.set_item(
            "carrier",
            if e.worker().is_some() {
                "worker"
            } else {
                "engine"
            },
        )?;
        out.set_item("input", e.input().map(|i| i.path))?;
        out.set_item("builder", e.worker().map(|b| b.path))?;
        Ok(out)
    }
}

pub(super) struct Projection {
    pub node: Node,
    pub incoming: Option<Link>,
    pub outgoing: Option<Link>,
}

impl Projection {
    pub(super) fn resolve(graph: &Bound<'_, PyList>, stage: u32) -> PyResult<Self> {
        let mut graph = Self::all(graph)?;
        if stage as usize >= graph.len() {
            return Err(PyValueError::new_err("invalid rust_full stage index"));
        }
        Ok(graph.swap_remove(stage as usize))
    }

    pub(super) fn all(graph: &Bound<'_, PyList>) -> PyResult<Vec<Self>> {
        let mut nodes = Vec::with_capacity(graph.len());
        for (index, entry) in graph.iter().enumerate() {
            let dict = entry.cast::<PyDict>()?;
            // An allowlist is also enforced at projection. Reject extensions
            // to this format here rather than silently forwarding user data.
            if dict.len() != 11 || !dict.contains("input")? || !dict.contains("processor")? {
                return Err(PyValueError::new_err(
                    "unexpected rust_full topology fields",
                ));
            }
            let node = dict.extract::<Node>()?;
            // Python booleans are ints, but never valid stage identities.
            if !dict
                .get_item("stage")?
                .is_some_and(|v| v.is_exact_instance_of::<pyo3::types::PyInt>())
                || !dict.get_item("sources")?.is_some_and(|v| {
                    v.cast::<PyList>().is_ok_and(|s| {
                        s.iter()
                            .all(|id| id.is_exact_instance_of::<pyo3::types::PyInt>())
                    })
                })
            {
                return Err(PyValueError::new_err("invalid rust_full stage identifiers"));
            }
            if node.stage as usize != index
                || node.sources.len() > 1
                || node.sources.iter().any(|&id| id >= node.stage)
                || node.sources.is_empty() && (node.input.is_some() || node.full)
            {
                return Err(PyValueError::new_err(format!(
                    "invalid rust_full sources at stage {index}"
                )));
            }
            nodes.push(node);
        }
        if nodes.len() < 2 {
            return Err(PyValueError::new_err(
                "rust_full requires a resolved local multi-stage graph",
            ));
        }
        let session = nodes[0].session.as_str();
        // Admit duplex only for model families with tested lifecycle rules.
        // Qwen duplex commits each utterance as a separate request on the
        // standard three-stage streaming graph, without resumable commits.
        let fish = nodes.len() == 4
            && nodes[0].role() == THINKER
            && nodes[0].multimodal
            && nodes[1].role() == ("turn_controller", "ar");
        if nodes.iter().any(|node| node.role() == MINI_TTS) {
            // The 5.5 turn deployment reuses the 4.5 codec builder.
            // Only the 5.5 duplex profile publishes unit-aligned windows.
            let mini = nodes.len() == 3
                && nodes[0].role() == LANGUAGE
                && nodes[0].multimodal
                && nodes[1].role() == MINI_TTS
                && nodes[2].role() == CODE2WAV
                && !nodes[2].multimodal;
            let codec = if !nodes[1].async_chunk {
                minicpm::FULL
            } else if nodes[1].input.as_deref() == Some(MINI55.path) && session == "duplex" {
                minicpm::UNIT
            } else {
                minicpm::STREAM
            };
            if nodes[1].input.as_deref() == Some(MINI55.path) && session == "duplex" {
                minicpm::language::check_decoder(graph.py())?;
            }
            if !mini || nodes[1].processor.as_deref() != Some(codec) {
                return Err(PyValueError::new_err(
                    "invalid MiniCPM-o language or codec route",
                ));
            }
        }
        let duplex = nodes[1].role() == MINI_TTS
            || fish
            || matches!(nodes[0].role(), ASR | JOY)
            || nodes[0].role() == ("personaplex", "ar")
            || matches!(
                nodes[0].processor.as_deref(),
                Some(QWEN3_STREAM | nemotron::THINKER)
            ) && nodes.len() == 3;
        if nodes.iter().any(|n| n.session != session)
            || !(session == "turn" && !fish || session == "duplex" && duplex)
        {
            return Err(PyValueError::new_err("unsupported rust_full session graph"));
        }
        let mut incoming = vec![None; nodes.len()];
        let mut outgoing = vec![None; nodes.len()];
        for target in &nodes {
            let Some(&id) = target.sources.first() else {
                continue;
            };
            let source = &nodes[id as usize];
            let mut candidates = EDGES.iter().filter(|edge| target.accepts(source, edge));
            let Some(edge) = candidates.next() else {
                return Err(PyValueError::new_err(format!(
                    "unsupported rust_full route {} -> {}",
                    id, target.stage
                )));
            };
            let link = Link {
                source: id,
                target: target.stage,
                edge,
            };
            if candidates.next().is_some() || outgoing[id as usize].replace(link).is_some() {
                return Err(PyValueError::new_err("ambiguous rust_full route"));
            }
            incoming[target.stage as usize] = Some(link);
        }
        for (index, node) in nodes.iter().enumerate() {
            let previous = incoming[index];
            let next = outgoing[index];
            // The Fish bridge deliberately bypasses its independent control
            // stage. No other isolated worker or skipped stage is valid.
            let controller = fish
                && index == 1
                && node.multimodal
                && previous.is_none()
                && next.is_none()
                && outgoing[0].is_some_and(|link| {
                    link.target == 2 && link.edge.context() == Some(Context::Utterance)
                })
                && node.async_chunk == nodes[0].async_chunk;
            if node.downstream != next.is_some()
                || node.processor.as_deref() != next.and_then(|l| l.edge.worker().map(|b| b.path))
                || (index > 0 && previous.is_none() && !controller)
                || (index + 1 < nodes.len() && next.is_none() && !controller)
            {
                return Err(PyValueError::new_err(format!(
                    "incomplete rust_full route at stage {index}"
                )));
            }
        }
        Ok(nodes
            .into_iter()
            .enumerate()
            .map(|(stage, node)| Self {
                node,
                incoming: incoming[stage],
                outgoing: outgoing[stage],
            })
            .collect())
    }

    pub(super) fn role(&self) -> &'static str {
        if self.incoming.is_some_and(|l| l.edge.worker().is_some()) {
            "receiver"
        } else if self.outgoing.is_some_and(|l| l.edge.worker().is_some()) {
            "sender"
        } else {
            "none"
        }
    }

    pub(super) fn report<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("stage", self.node.stage)?;
        out.set_item("role", self.role())?;
        out.set_item("model_stage", &self.node.model_stage)?;
        out.set_item("worker_type", &self.node.worker_type)?;
        out.set_item("session", &self.node.session)?;
        out.set_item("incoming", self.incoming.map(|l| l.report(py)).transpose()?)?;
        out.set_item("outgoing", self.outgoing.map(|l| l.report(py)).transpose()?)?;
        Ok(out)
    }
}

pub(super) fn check(
    routes: &[Py<StageRoute>],
    sources: &[Vec<u32>],
    inputs: &[Option<String>],
    multimodal: Option<&[bool]>,
) -> PyResult<()> {
    for (index, route) in routes.iter().enumerate() {
        let item = route.get();
        let Some(p) = &item.projection else {
            return Err(PyValueError::new_err(
                "missing projected rust_full worker route",
            ));
        };
        if index != item.stage as usize
            || p.node.sources != sources[index]
            || p.node.input != inputs[index]
            || multimodal.is_some_and(|flags| flags[index] != p.node.multimodal)
        {
            return Err(PyValueError::new_err(format!(
                "engine metadata disagrees with rust_full route at stage {index}"
            )));
        }
        for edge in [p.incoming, p.outgoing].into_iter().flatten() {
            let counterpart = if edge.source == item.stage {
                edge.target
            } else {
                edge.source
            };
            let peer = routes
                .get(counterpart as usize)
                .and_then(|s| s.get().projection.as_ref());
            let matched = peer.is_some_and(|peer| {
                let other = if edge.source == item.stage {
                    peer.incoming
                } else {
                    peer.outgoing
                };
                p.node.session == peer.node.session
                    && other.is_some_and(|candidate| {
                        candidate.source == edge.source
                            && candidate.target == edge.target
                            && std::ptr::eq(candidate.edge, edge.edge)
                    })
            });
            if !matched {
                return Err(PyValueError::new_err(format!(
                    "rust_full peer mismatch at stage {index}"
                )));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_changing_engine_edge_checks_both_modes_distance_and_multimodal() {
        // Exercise the same matcher with a synthetic stream→full bridge.
        // It deliberately is not a loadable model profile.
        let edge = Edge {
            mode: Mode::Stream,
            from: THINKER,
            to: TALKER,
            carrier: Carrier::Engine {
                input: &HIGGS_V2_INPUT,
                context: Context::Stateless,
                target_mode: Mode::Full,
                distance: 2,
                multimodal: true,
            },
            can_start: true,
            can_end: true,
        };
        let mut source = Node {
            stage: 0,
            model_stage: THINKER.0.into(),
            worker_type: "ar".into(),
            async_chunk: true,
            session: "turn".into(),
            sources: vec![],
            input: None,
            processor: None,
            multimodal: false,
            full: false,
            downstream: true,
        };
        let mut target = Node {
            stage: 2,
            model_stage: TALKER.0.into(),
            async_chunk: false,
            multimodal: true,
            input: Some(HIGGS_V2_INPUT.path.into()),
            sources: vec![0],
            downstream: false,
            worker_type: "ar".into(),
            session: "turn".into(),
            processor: None,
            full: false,
        };
        assert!(target.accepts(&source, &edge));
        target.stage = 1;
        assert!(!target.accepts(&source, &edge));
        target.stage = 2;
        target.multimodal = false;
        assert!(!target.accepts(&source, &edge));
        target.multimodal = true;
        target.async_chunk = true;
        assert!(!target.accepts(&source, &edge));
        target.async_chunk = false;
        source.async_chunk = false;
        assert!(!target.accepts(&source, &edge));
    }
}
