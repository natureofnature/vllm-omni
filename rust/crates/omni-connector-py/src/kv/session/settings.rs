// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Validate the injected stage graph once. The running session never consults
//! mutable Python configuration or model callbacks.
use super::*;
use pyo3::types::{PyBool, PyInt, PyString};

pub(super) fn bagel(value: Option<&Bound<'_, PyAny>>) -> PyResult<bool> {
    let Some(value) = value else { return Ok(false) };
    let name = if value.is_instance_of::<PyString>() {
        value.extract::<String>()?
    } else {
        format!(
            "{}.{}",
            value.getattr("__module__")?.extract::<String>()?,
            value.getattr("__name__")?.extract::<String>()?
        )
    };
    if name != crate::kv::BAGEL_COLLECTOR {
        return Err(invalid(format!("unsupported native KV collector {name}")));
    }
    Ok(true)
}

pub(super) fn flag(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<bool> {
    dict.get_item(key)?.map_or(Ok(false), |v| v.extract())
}

fn number(dict: &Bound<'_, PyDict>, key: &str, default: f64) -> PyResult<f64> {
    match dict.get_item(key)? {
        None => Ok(default),
        Some(v) if !v.is_instance_of::<PyBool>() => v.extract(),
        _ => Err(invalid(format!("invalid {key}"))),
    }
}

pub(super) fn integer(value: &Bound<'_, PyAny>) -> PyResult<u32> {
    if value.is_instance_of::<PyInt>() && !value.is_instance_of::<PyBool>() {
        return value.extract();
    }
    if let Ok(s) = value.extract::<&str>() {
        if let Ok(n) = s.parse::<u32>() {
            return Ok(n);
        }
    }
    Err(invalid(
        "expected a nonnegative integer for a KV stage, port or rank",
    ))
}

fn stage(cfg: &Bound<'_, PyDict>, name: &str) -> PyResult<Option<u32>> {
    cfg.get_item(name)?
        .filter(|v| !v.is_none())
        .map(|v| integer(&v))
        .transpose()
}

#[derive(Clone, PartialEq)]
pub(super) struct Address {
    pub host: String,
    pub port: u16,
}

impl Address {
    pub fn resolve(info: Option<&Bound<'_, PyDict>>, stage: Option<u32>) -> PyResult<Option<Self>> {
        let Some(info) = info.filter(|i| !i.is_empty()) else {
            return Ok(None);
        };
        if info.contains("host")? {
            return Self::parse(info).map(Some);
        }
        if let Some(stage) = stage {
            let a = info.get_item(stage)?;
            let b = info.get_item(stage.to_string())?;
            if let (Some(a), Some(b)) = (&a, &b) {
                if !a.eq(b)? {
                    return Err(invalid("conflicting KV sender entries"));
                }
            }
            if let Some(v) = a.or(b) {
                return Self::parse(v.cast::<PyDict>()?).map(Some);
            }
        }
        let mut only = None;
        for (_, value) in info.iter() {
            if let Ok(candidate) = value.cast::<PyDict>() {
                if candidate.contains("host")? {
                    if only.is_some() {
                        return Err(invalid("ambiguous KV sender stage"));
                    }
                    only = Some(Self::parse(candidate)?);
                }
            }
        }
        only.map(Some)
            .ok_or_else(|| invalid("unresolved KV sender"))
    }

    fn parse(dict: &Bound<'_, PyDict>) -> PyResult<Self> {
        let host = required(dict, "host")?.extract::<String>()?;
        let port = integer(&required(dict, "zmq_port")?)?;
        if host.trim().is_empty() || !(1..=65535).contains(&port) {
            return Err(invalid("invalid KV sender host or port"));
        }
        Ok(Self {
            host,
            port: port as u16,
        })
    }

    pub fn metadata<'py>(&self, py: Python<'py>, rank: usize) -> PyResult<Bound<'py, PyDict>> {
        let port = omni_connector_runtime::kv::rank_port(self.port, rank).map_err(invalid)?;
        let meta = PyDict::new(py);
        meta.set_item("source_host", &self.host)?;
        meta.set_item("source_port", port)?;
        Ok(meta)
    }
}

pub(super) struct Settings {
    pub topo: Topology,
    pub send: bool,
    pub recv: bool,
    pub timeout: Duration,
    pub prefetch: bool,
    pub ratio: f64,
    pub collector: bool,
    pub tp_pair: bool,
    pub stage: Option<u32>,
    pub source: Option<u32>,
    pub target: Option<u32>,
    pub connector: Option<String>,
    pub role: Option<String>,
    pub scope: Option<String>,
    pub configured_sender: Option<Address>,
}

impl Settings {
    pub fn paired(&self) -> bool {
        self.connector.as_deref() == Some("MooncakeTransferEngineConnector")
    }

    pub fn registered_read(&self) -> bool {
        self.connector
            .as_deref()
            .is_some_and(crate::provider::is_device_read)
    }

    pub fn fixed_endpoint(&self) -> bool {
        self.paired() || self.registered_read()
    }
    pub fn validate_groups(&self, groups: &Groups) -> PyResult<()> {
        if self.tp_pair {
            if groups.world.size != 2
                || groups.world.rank != groups.tp.rank
                || groups.cfg.size != 1
                || groups.sp.size != 1
            {
                return Err(invalid("paired TP2 requires world=TP, rank matching and no CFG or sequence parallelism"));
            }
        } else if self.fixed_endpoint() && groups.world.size != 1 {
            return Err(invalid("paired transfer requires one rank per stage"));
        }
        Ok(())
    }

    pub fn parse(
        cfg: &Bound<'_, PyDict>,
        collector: bool,
        rank: usize,
        world: usize,
    ) -> PyResult<Self> {
        for name in [
            "kv_send_key_builder",
            "kv_recv_key_builder",
            "kv_payload_merger",
            "kv_payload_slicer",
        ] {
            if cfg.get_item(name)?.is_some_and(|v| !v.is_none()) {
                return Err(invalid(format!("unsupported native KV hook {name}")));
            }
        }
        let send = flag(cfg, "need_send_cache")?;
        let recv = flag(cfg, "need_recv_cache")?;
        let local = stage(cfg, "stage_id")?;
        let source = stage(cfg, "omni_from_stage")?;
        let target = stage(cfg, "omni_to_stage")?;
        if send || recv {
            let (Some(stage), Some(from), Some(to)) = (local, source, target) else {
                return Err(invalid(
                    "native KV requires stage_id, omni_from_stage and omni_to_stage",
                ));
            };
            if from == to || (send && stage != from) || (recv && stage != to) {
                return Err(invalid("KV edge does not match stage and direction"));
            }
            if recv {
                if let Some(sources) = cfg
                    .get_item("engine_input_source")?
                    .filter(|v| !v.is_none())
                {
                    let inputs = sources.cast::<PyList>()?;
                    if !inputs.is_empty() && integer(&inputs.get_item(0)?)? != from {
                        return Err(invalid("KV engine input does not match source stage"));
                    }
                }
            }
        }
        let topo = if let Some(v) = cfg.get_item("rank_mapping")? {
            let map = v.cast::<PyDict>()?;
            let from = integer(&required(map, "from_tp")?)? as usize;
            let to = integer(&required(map, "to_tp")?)? as usize;
            if (send && from != world) || (recv && to != world) {
                return Err(invalid("KV rank mapping disagrees with local TP group"));
            }
            Topology::new(from, to, rank).map_err(invalid)?
        } else if send || recv {
            return Err(invalid("native KV transfer requires rank_mapping"));
        } else {
            Topology::new(world, world, rank).map_err(invalid)?
        };
        let mut connector = None;
        let mut role = None;
        let mut scope = None;
        let mut configured_sender = None;
        let mut tp_pair = false;
        let mut on_device = false;
        if let Some(v) = cfg.get_item("connector_config")?.filter(|v| !v.is_none()) {
            let extra = v.cast::<PyDict>()?;
            connector = Some(required(extra, "type")?.extract::<String>()?);
            if connector
                .as_deref()
                .is_some_and(crate::provider::is_device_read)
                && (send == recv || topo.sizes() != (1, 1, 0))
            {
                return Err(invalid(
                    "device READ requires one cache direction and one rank per stage",
                ));
            }
            scope = extra
                .get_item("wakeup_scope")?
                .and_then(|s| s.extract::<String>().ok());
            tp_pair = extra.contains("paired_kv_layout")?;
            if tp_pair {
                if connector.as_deref() != Some("MooncakeTransferEngineConnector")
                    || !matches!(topo.sizes(), (2, 2, 0..=1))
                    || send == recv
                    || source != Some(0)
                    || target != Some(1)
                    || local != Some(recv as u32)
                    || collector
                    || flag(cfg, "enable_kv_async_prefetch")?
                    || extra.contains("_paired_kv_rank")?
                {
                    return Err(invalid("paired TP2 is restricted to one rank-matched cache transfer without prefetch"));
                }
            } else if connector.as_deref() == Some("MooncakeTransferEngineConnector")
                && topo.sizes() != (1, 1, 0)
            {
                return Err(invalid("paired transfer requires one rank per stage"));
            }
            if recv && connector.as_deref() == Some("NixlConnector") {
                // An explicitly configured cache sender advertises its
                // already-projected rank-zero address, just like the engine.
                configured_sender = super::stage::configured_sender(extra)?;
                if let Some(sender) = &configured_sender {
                    omni_connector_runtime::kv::rank_port(sender.port, topo.sizes().0 - 1)
                        .map_err(invalid)?;
                }
            }
            role = extra
                .get_item("role")?
                .map(|s| s.extract::<String>())
                .transpose()?;
            if let Some(id) = stage(extra, "stage_id")? {
                if Some(id) != local {
                    return Err(invalid("KV endpoint belongs to a different stage"));
                }
            }
            if let Some(pool) = extra.get_item("memory_pool_device")? {
                on_device = !pool.extract::<String>()?.eq_ignore_ascii_case("cpu");
            }
        } else if send || recv {
            return Err(invalid("native KV requires connector_config"));
        }
        let timeout = duration(number(cfg, "recv_timeout", 30.0)?)?;
        let ratio = number(cfg, "kv_prefetch_min_free_mem_ratio", 0.0)?;
        if !(0.0..=1.0).contains(&ratio) {
            return Err(invalid("invalid KV prefetch memory threshold"));
        }
        let prefetch = flag(cfg, "enable_kv_async_prefetch")? && recv && !on_device && !collector;
        Ok(Self {
            topo,
            send,
            recv,
            timeout,
            ratio,
            prefetch,
            collector,
            tp_pair,
            stage: local,
            source,
            target,
            connector,
            role,
            scope,
            configured_sender,
        })
    }

    pub fn edge(&self) -> PyResult<(String, String)> {
        self.source
            .zip(self.target)
            .map(|(a, b)| (a.to_string(), b.to_string()))
            .ok_or_else(|| invalid("native KV stage edge not configured"))
    }

    pub fn snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let config = namespace(py)?;
        let connector = if let Some(name) = &self.connector {
            let dict = PyDict::new(py);
            dict.set_item("type", name)?;
            dict.set_item("stage_id", self.stage)?;
            if let Some(role) = &self.role {
                dict.set_item("role", role)?;
            }
            Some(dict)
        } else {
            None
        };
        config.setattr("connector_config", connector)?;
        config.setattr("stage_id", self.stage)?;
        config.setattr("from_stage", self.source.map(|s| s.to_string()))?;
        config.setattr("to_stage", self.target.map(|s| s.to_string()))?;
        config.setattr("need_send_cache", self.send)?;
        config.setattr("need_recv_cache", self.recv)?;
        config.setattr("enable_kv_async_prefetch", self.prefetch)?;
        config.setattr("recv_timeout", self.timeout.as_secs_f64())?;
        config.setattr("kv_prefetch_min_free_mem_ratio", self.ratio)?;
        config.setattr("from_tp", self.topo.sizes().0)?;
        config.setattr("to_tp", self.topo.sizes().1)?;
        Ok(config)
    }
}
