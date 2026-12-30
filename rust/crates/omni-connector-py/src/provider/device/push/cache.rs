// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! One fixed, rank-matched KV pair per process. The admission identity
//! covers both pairs. Each control channel additionally binds its own
//! rank and the two live engine incarnations.
use super::{ordered::Ordered, Config};
use omni_connector_runtime::control::transfer::{Realm, Rights, PAGE};
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyBool, PyDict},
};
use sha2::{Digest, Sha256};

#[derive(Clone, PartialEq, Eq)]
pub(crate) struct Pair {
    pub identity: String,
    rank: usize,
    layers: usize,
    dtype: String,
    heads: usize,
    dim: usize,
    max_tokens: usize,
}

fn invalid() -> PyErr {
    PyValueError::new_err("invalid paired Mooncake TP2 cache layout or route")
}
fn number(dict: &Bound<'_, PyDict>, name: &str) -> PyResult<usize> {
    let raw = dict.get_item(name)?.ok_or_else(invalid)?;
    if raw.is_instance_of::<PyBool>() {
        return Err(invalid());
    }
    raw.extract()
}
fn text(dict: &Bound<'_, PyDict>, name: &str) -> PyResult<String> {
    dict.get_item(name)?.ok_or_else(invalid)?.extract()
}

impl Pair {
    pub(super) fn parse(extra: &Bound<'_, PyDict>, cfg: &Config) -> PyResult<Option<Self>> {
        let Some(declared) = extra.get_item("paired_kv_layout")? else {
            return if extra.contains("_paired_kv_rank")? {
                Err(invalid())
            } else {
                Ok(None)
            };
        };
        let layout = declared.cast::<PyDict>()?;
        let rank = number(extra, "_paired_kv_rank")?;
        let scope = text(extra, "wakeup_scope")?;
        let (sender, receiver) = match (&cfg.receiver, &cfg.sender) {
            (Some(dst), None) => (&cfg.bind, dst),
            (None, Some(src)) => (src, &cfg.bind),
            _ => return Err(invalid()),
        };
        if layout.len() != 6
            || number(layout, "version")? != 1
            || rank > 1
            || number(extra, "stage_id")? != usize::from(cfg.sender.is_some())
            || scope.trim().is_empty()
            || sender.host != "127.0.0.1"
            || receiver.host != sender.host
            || text(extra, "memory_pool_device")? != "cpu"
        {
            return Err(invalid());
        }
        let layers = number(layout, "layers")?;
        let heads = number(layout, "heads_per_rank")?;
        let dim = number(layout, "head_dim")?;
        let max_tokens = number(layout, "max_tokens")?;
        let dtype = text(layout, "dtype")?;
        let bytes = match dtype.as_str() {
            "bfloat16" | "float16" => 2usize,
            "float32" => 4,
            _ => return Err(invalid()),
        };
        // Account for both K and V, plus a header allowance and the
        // control protocol's guard pages. Every actual frame is bounded
        // again by the arena, including its variable-length metadata.
        let min = [layers, heads, dim, max_tokens]
            .into_iter()
            .try_fold(2 * bytes, |total, n| {
                total.checked_mul(n).filter(|size| *size != 0)
            })
            .and_then(|payload| payload.checked_add((64 << 10) + 2 * PAGE))
            .ok_or_else(invalid)?;
        if cfg.size < min {
            return Err(PyValueError::new_err(
                "Mooncake pool cannot hold one maximum-length KV shard",
            ));
        }
        let offset =
            omni_connector_runtime::kv::rank_port(1, rank).map_err(PyValueError::new_err)? - 1;
        let ports = (
            sender.port.checked_sub(offset).ok_or_else(invalid)?,
            receiver.port.checked_sub(offset).ok_or_else(invalid)?,
        );
        let encoded = serde_json::to_vec(&(
            "omni-hunyuan-kv-tp2-v1",
            &scope,
            (0, 1),
            2,
            0,
            &sender.host,
            ports,
            (
                cfg.protocol.name(),
                cfg.protocol.sdk_sha256(),
                cfg.size,
                cfg.slots,
                cfg.timeout,
                cfg.ttl,
                cfg.query,
            ),
            (layers, heads, dim, max_tokens, &dtype),
        ))
        .map_err(|_| invalid())?;
        let identity = format!("{:x}", Sha256::digest(encoded));
        Ok(Some(Self {
            identity,
            rank,
            layers,
            dtype,
            heads,
            dim,
            max_tokens,
        }))
    }

    pub(super) fn rights(&self, cfg: &Config) -> PyResult<Ordered> {
        let sending = cfg.receiver.is_some();
        let peer = cfg
            .receiver
            .as_ref()
            .or(cfg.sender.as_ref())
            .ok_or_else(invalid)?;
        let identity = format!(
            "{:x}",
            Sha256::digest(format!("{}:{}", self.identity, self.rank))
        );
        let realm = Realm::new(&identity, 0, 1, sending, &peer.host, peer.port)?;
        let mut rights = Rights::default();
        if sending {
            rights.outbound = Some(realm);
        } else {
            rights.inbound = Some(realm);
        }
        Ok(Ordered {
            rights,
            incoming_quota: None,
        })
    }

    pub(super) fn wire(&self, key: &str) -> PyResult<String> {
        if !key.ends_with("@0_1") {
            return Err(invalid());
        }
        crate::provider::physical_key("MooncakeTransferEngineConnector", &self.identity, key, 0, 1)
            .map_err(PyValueError::new_err)
    }

    pub(crate) fn validate(
        &self,
        layers: &[Vec<Option<Bound<'_, PyAny>>>; 2],
        metadata: &Bound<'_, PyDict>,
    ) -> PyResult<()> {
        let tokens = number(metadata, "seq_len")?;
        if tokens == 0 || tokens > self.max_tokens || number(metadata, "num_layers")? != self.layers
        {
            return Err(invalid());
        }
        let dtype = metadata.py().import("torch")?.getattr(&self.dtype)?;
        for side in layers {
            if side.len() != self.layers {
                return Err(invalid());
            }
            for item in side {
                let tensor = item.as_ref().ok_or_else(invalid)?;
                if tensor.getattr("shape")?.extract::<Vec<usize>>()?
                    != [tokens, self.heads, self.dim]
                    || !tensor.getattr("dtype")?.eq(&dtype)?
                {
                    return Err(invalid());
                }
            }
        }
        Ok(())
    }
}
