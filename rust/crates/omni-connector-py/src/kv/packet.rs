// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Own the per-layer packet layout and all rank selection. Cache tensors
//! remain torch objects; copying a packet only borrows its storage.

use super::*;

pub(super) const NAMES: [&str; 2] = ["key_cache", "value_cache"];
pub(super) type Layer<'py> = Option<Bound<'py, PyAny>>;

#[derive(Clone)]
pub(super) struct Packet<'py> {
    pub request: String,
    pub blocks: Vec<i64>,
    pub metadata: Bound<'py, PyDict>,
    pub layers: [Vec<Layer<'py>>; 2],
}

impl<'py> Packet<'py> {
    pub fn read(data: &Bound<'py, PyAny>) -> PyResult<Self> {
        let fetch = |name: &str| match data.cast::<PyDict>() {
            Ok(dict) => required(dict, name),
            Err(_) => data.getattr(name),
        };
        let request = fetch("request_id")?.extract::<String>()?;
        let blocks = fetch("block_ids")?.extract::<Vec<i64>>()?;
        let metadata = fetch("metadata")?.cast_into::<PyDict>()?;
        let obj = fetch("layer_blocks")?.cast_into::<PyDict>()?;
        let tensor = data.py().import("torch")?.getattr("Tensor")?;
        let mut layers = [Vec::new(), Vec::new()];
        for (name, slots) in NAMES.into_iter().zip(&mut layers) {
            for item in required(&obj, name)?.try_iter()? {
                let value = item?;
                if !value.is_none() && !value.is_instance(&tensor)? {
                    return Err(PyTypeError::new_err(
                        "expected a tensor or None for a KV layer",
                    ));
                }
                slots.push((!value.is_none()).then_some(value));
            }
        }
        let out = Self {
            request,
            blocks,
            metadata,
            layers,
        };
        out.validate()?;
        Ok(out)
    }

    pub fn validate(&self) -> PyResult<()> {
        if self.request.is_empty()
            || self.layers[0].len() != self.layers[1].len()
            || self.layers[0].iter().all(Option::is_none)
        {
            return Err(PyValueError::new_err("empty or unpaired KV packet"));
        }
        Ok(())
    }

    pub fn into_dict(self) -> PyResult<Bound<'py, PyDict>> {
        let py = self.metadata.py();
        let data = PyDict::new(py);
        let layers = PyDict::new(py);
        for (name, slots) in NAMES.into_iter().zip(self.layers) {
            layers.set_item(name, PyList::new(py, slots)?)?;
        }
        data.set_item("request_id", self.request)?;
        data.set_item("block_ids", self.blocks)?;
        data.set_item("metadata", self.metadata)?;
        data.set_item("layer_blocks", layers)?;
        Ok(data)
    }

    pub fn for_target(&self, topo: Topology, target: usize) -> PyResult<Self> {
        if self.active_slice()?.is_some() {
            return Err(PyValueError::new_err(
                "cannot reslice a KV shard for another send",
            ));
        }
        if !topo
            .targets()
            .map_err(PyValueError::new_err)?
            .contains(&target)
        {
            return Err(PyValueError::new_err("KV target not served by this rank"));
        }
        let mut packet = self.clone();
        if let Some(plan) = topo.slice(target).map_err(PyValueError::new_err)? {
            packet.slice(topo, plan, target, true)?;
        }
        Ok(packet)
    }

    fn slice(
        &mut self,
        topo: Topology,
        plan: HeadSlice,
        target: usize,
        sender: bool,
    ) -> PyResult<()> {
        let (from, to, rank) = topo.sizes();
        let tag = PyDict::new(self.metadata.py());
        tag.set_item("applied", true)?;
        tag.set_item("side", if sender { "sender" } else { "receiver" })?;
        tag.set_item("target_rank", target)?;
        if sender {
            tag.set_item("source_rank", rank)?;
        }
        tag.set_item("from_tp", from)?;
        tag.set_item("to_tp", to)?;
        tag.set_item("offset_in_shard", plan.offset)?;
        tag.set_item("num_slices", plan.parts)?;
        self.metadata = self.metadata.copy()?;
        self.metadata.set_item("tp_head_slice", tag)?;
        for layer in self.layers.iter_mut().flatten().flatten() {
            let heads = *shape(layer)?
                .get(1)
                .ok_or_else(|| PyValueError::new_err("missing KV head dimension"))?;
            let span = plan.span(heads).map_err(PyValueError::new_err)?;
            *layer = layer
                .call_method1("narrow", (1, span.start, span.len()))?
                .call_method0("contiguous")?;
        }
        Ok(())
    }

    fn active_slice(&self) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(tag) = self.metadata.get_item("tp_head_slice")? else {
            return Ok(None);
        };
        let tag = tag.cast_into::<PyDict>()?;
        let applied = required(&tag, "applied")?.extract::<bool>()?;
        Ok(applied.then_some(tag))
    }

    fn already_sliced(&self, topo: Topology, plan: HeadSlice) -> PyResult<bool> {
        let Some(tag) = self.active_slice()? else {
            return Ok(false);
        };
        let receiver = match required(&tag, "side")?.extract::<String>()?.as_str() {
            "sender" => false,
            "receiver" => true,
            _ => return Err(PyValueError::new_err("unexpected KV slice side")),
        };
        let (from, to, rank) = topo.sizes();
        for (name, expected) in [
            ("target_rank", rank),
            ("source_rank", rank / plan.parts),
            ("from_tp", from),
            ("to_tp", to),
            ("offset_in_shard", plan.offset),
            ("num_slices", plan.parts),
        ] {
            if name == "source_rank" && receiver && !tag.contains(name)? {
                continue;
            }
            let value = required(&tag, name)?;
            if value.is_instance_of::<pyo3::types::PyBool>()
                || value.extract::<usize>()? != expected
            {
                return Err(PyValueError::new_err(format!("unexpected KV slice {name}")));
            }
        }
        Ok(true)
    }
}

pub(super) fn assemble(topo: Topology, mut shards: Vec<Packet<'_>>) -> PyResult<Packet<'_>> {
    let expected = topo.sources().map_err(PyValueError::new_err)?.len();
    if shards.len() != expected {
        return Err(PyValueError::new_err("incomplete set of KV source ranks"));
    }
    let mut base = shards.remove(0);
    let (_, _, rank) = topo.sizes();
    if let Some(plan) = topo.slice(rank).map_err(PyValueError::new_err)? {
        if !base.already_sliced(topo, plan)? {
            base.slice(topo, plan, rank, false)?;
        }
    } else {
        for packet in std::iter::once(&base).chain(&shards) {
            if packet.active_slice()?.is_some() {
                return Err(PyValueError::new_err(
                    "unexpected KV slice on an unsliced route",
                ));
            }
        }
    }
    if shards.is_empty() {
        return Ok(base);
    }
    let py = base.metadata.py();
    let torch = py.import("torch")?;
    for shard in &shards {
        if shard.request != base.request
            || shard.blocks != base.blocks
            || shard.layers[0].len() != base.layers[0].len()
        {
            return Err(PyValueError::new_err(
                "mismatched KV request, blocks or layer count",
            ));
        }
        for name in ["block_size", "dtype", "seq_len", "num_layers"] {
            let expected = base.metadata.get_item(name)?;
            let actual = shard.metadata.get_item(name)?;
            let same = match (expected, actual) {
                (None, None) => true,
                (Some(a), Some(b)) => a.eq(b)?,
                _ => false,
            };
            if !same {
                return Err(PyValueError::new_err(format!("mismatched KV shard {name}")));
            }
        }
    }
    for (cache, slots) in base.layers.iter_mut().enumerate() {
        for (index, slot) in slots.iter_mut().enumerate() {
            let group = PyList::empty(py);
            for value in std::iter::once(&*slot)
                .chain(shards.iter().map(|p| &p.layers[cache][index]))
                .flatten()
            {
                if let Some(first) = slot.as_ref() {
                    if !first.getattr("dtype")?.eq(value.getattr("dtype")?)? {
                        return Err(PyValueError::new_err("mismatched KV shard dtypes"));
                    }
                }
                group.append(value)?;
            }
            if group.is_empty() {
                continue;
            }
            if group.len() != expected {
                return Err(PyValueError::new_err(
                    "partially missing KV layer across ranks",
                ));
            }
            *slot = Some(
                torch
                    .call_method1("cat", (group, 1))?
                    .call_method0("contiguous")?,
            );
        }
    }
    Ok(base)
}

fn normalize<'py>(
    layer: &Bound<'py, PyAny>,
    tensor: &Bound<'py, PyAny>,
    block: usize,
) -> PyResult<Option<[Bound<'py, PyAny>; 2]>> {
    if layer.is_instance(tensor)? {
        let pair = match kv::layout(&shape(layer)?, block) {
            Some(Layout::Packed) => {
                let parts = layer
                    .call_method1("transpose", (1, 2))?
                    .call_method1("chunk", (2, -1))?;
                [parts.get_item(0)?, parts.get_item(1)?]
            }
            Some(Layout::Stacked(axis)) => [
                layer.call_method1("select", (axis, 0))?,
                layer.call_method1("select", (axis, 1))?,
            ],
            None => return Ok(None),
        };
        return Ok(Some(pair));
    }
    if let Ok(seq) = layer.cast::<PyTuple>() {
        if seq.len() == 2 {
            let (k, v) = (seq.get_item(0)?, seq.get_item(1)?);
            if k.is_instance(tensor)?
                && v.is_instance(tensor)?
                && shape(&k)?.len() >= 2
                && shape(&v)?.len() >= 2
            {
                return Ok(Some([k, v]));
            }
        }
    }
    Ok(None)
}

pub(super) fn extract<'py>(
    request: String,
    blocks: Vec<i64>,
    seq_len: usize,
    caches: &Bound<'py, PyAny>,
    block_size: usize,
    cache_dtype: &str,
    custom: Option<&Bound<'py, PyDict>>,
) -> PyResult<Option<Packet<'py>>> {
    if request.is_empty() {
        return Err(PyValueError::new_err("empty KV request ID"));
    }
    if block_size == 0 {
        return Err(PyValueError::new_err("zero KV block size"));
    }
    let py = caches.py();
    let tensor = py.import("torch")?.getattr("Tensor")?;
    let mut layers: [Vec<Layer>; 2] = [Vec::new(), Vec::new()];
    for item in caches.try_iter()? {
        let mut row = [None, None];
        let item = item?;
        if !item.is_none() {
            let pair = normalize(&item, &tensor, block_size)?
                .ok_or_else(|| PyValueError::new_err("unsupported KV layer layout"))?;
            let count = pair[0].len()?;
            if pair[1].len()? != count {
                return Err(PyValueError::new_err(
                    "mismatched key and value block counts",
                ));
            }
            let valid = PyList::empty(py);
            for &id in &blocks {
                if id < 0 || (id as usize) >= count {
                    return Err(PyValueError::new_err("KV block ID outside layer storage"));
                }
                valid.append(id)?;
            }
            if !valid.is_empty() {
                for (slot, source) in row.iter_mut().zip(pair) {
                    let flat = source.get_item(&valid)?.call_method1("flatten", (0, 1))?;
                    if flat.len()? < seq_len {
                        return Err(PyValueError::new_err(
                            "KV blocks shorter than requested sequence",
                        ));
                    }
                    *slot = Some(
                        flat.call_method1("narrow", (0, 0, seq_len))?
                            .call_method0("detach")?
                            .call_method0("contiguous")?,
                    );
                }
            }
        }
        for (dst, item) in layers.iter_mut().zip(row) {
            dst.push(item);
        }
    }
    if layers[0].iter().all(Option::is_none) {
        return Ok(None);
    }
    let metadata = PyDict::new(py);
    metadata.set_item("block_size", block_size)?;
    metadata.set_item("num_layers", layers[0].len())?;
    metadata.set_item("dtype", cache_dtype)?;
    metadata.set_item("seq_len", seq_len)?;
    if let Some(extra) = custom {
        metadata.update(extra.as_mapping())?;
    }
    Ok(Some(Packet {
        request,
        blocks,
        metadata,
        layers,
    }))
}
