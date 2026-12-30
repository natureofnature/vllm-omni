// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Output copy plans for the opt-in native data plane. The runner owns
//! streams and events. Torch owns allocations and all tensor operations.

mod partition;
mod prefix;
mod qwen;
mod routing;
mod rows;
mod tree;
mod tx;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("SNAPSHOT_API_VERSION", 1)?;
    prefix::register(module)?;
    tx::register(module)?;
    module.add_class::<SnapshotPlan>()?;
    module.add_function(wrap_pyfunction!(copy_prepacked_output, module)?)?;
    module.add_function(wrap_pyfunction!(rows::row_snapshot_partitioned, module)?)?;
    module.add_function(wrap_pyfunction!(rows::copy_row_snapshot, module)?)?;
    module.add_function(wrap_pyfunction!(qwen::qwen3_frame_finalizer, module)?)?;
    module.add_function(wrap_pyfunction!(tree::copy_output_tree, module)?)?;
    module.add_function(wrap_pyfunction!(tree::merge_output_trees, module)?)?;
    module.add_function(wrap_pyfunction!(partition::partition_output, module)?)?;
    module.add_function(wrap_pyfunction!(partition::client_output, module)?)?;
    Ok(())
}

struct Span {
    index: usize,
    offset: usize,
    count: usize,
    shape: Py<PyAny>,
}

struct Group {
    dtype: Py<PyAny>,
    device: Py<PyAny>,
    spans: Vec<Span>,
    size: usize,
    slab: Option<Py<PyAny>>,
}

fn advance(offset: usize, count: usize) -> PyResult<usize> {
    offset
        .checked_add(count)
        .filter(|total| *total <= isize::MAX as usize)
        .ok_or_else(|| PyValueError::new_err("snapshot offset overflow"))
}

impl Group {
    fn copy_to_cpu(
        &self,
        leaves: &Bound<'_, PyList>,
        copy_tensor: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let py = leaves.py();
        let slab = self
            .slab
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("incomplete snapshot plan"))?;
        let mut cpu = copy_tensor.call1((slab.bind(py),))?;
        if !cpu.getattr("device")?.getattr("type")?.eq("cpu")? {
            return Err(PyValueError::new_err(
                "snapshot copy did not produce a CPU tensor",
            ));
        }
        if self.device.bind(py).getattr("type")?.eq("cpu")?
            && cpu
                .call_method0("untyped_storage")?
                .is(&slab.bind(py).call_method0("untyped_storage")?)
        {
            cpu = cpu.call_method0("clone")?;
        }
        self.views(&cpu, leaves)
    }

    fn append(&mut self, index: usize, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let count: usize = value.call_method0("numel")?.extract()?;
        let offset = self.size;
        self.size = advance(offset, count)?;
        self.spans.push(Span {
            index,
            offset,
            count,
            shape: value.getattr("shape")?.unbind(),
        });
        Ok(())
    }

    fn views(&self, slab: &Bound<'_, PyAny>, leaves: &Bound<'_, PyList>) -> PyResult<()> {
        let py = slab.py();
        if slab.call_method0("numel")?.extract::<usize>()? != self.size
            || !slab.getattr("dtype")?.is(self.dtype.bind(py))
        {
            return Err(PyValueError::new_err("snapshot copy changed dtype or size"));
        }
        for part in &self.spans {
            let view = slab
                .call_method1("narrow", (0, part.offset, part.count))?
                .call_method1("view", (part.shape.bind(py),))?;
            leaves.set_item(part.index, view)?;
        }
        Ok(())
    }

    // Only a producer explicitly promising a private per-forward allocation
    // can share that allocation. Adjacent slices must be in exact wire order.
    fn existing<'py>(&self, values: &Bound<'py, PyList>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let first = values.get_item(0)?;
        let storage = first.call_method0("untyped_storage")?;
        let offset = first.call_method0("storage_offset")?.extract::<usize>()?;
        // as_strided inherits the first view's logical bits for the entire
        // slab. Mixed negative/conjugate views need a value-preserving copy.
        let bits = |value: &Bound<'py, PyAny>| -> PyResult<_> {
            Ok((
                value.call_method0("is_neg")?.is_truthy()?,
                value.call_method0("is_conj")?.is_truthy()?,
            ))
        };
        let first_bits = bits(&first)?;
        for (value, span) in values.iter().zip(&self.spans) {
            if !value.call_method0("is_contiguous")?.is_truthy()?
                || !value.call_method0("untyped_storage")?.is(&storage)
                || bits(&value)? != first_bits
                || value.call_method0("storage_offset")?.extract::<usize>()?
                    != advance(offset, span.offset)?
            {
                return Ok(None);
            }
        }
        Ok(Some(first.call_method1(
            "as_strided",
            ((self.size,), (1,), offset),
        )?))
    }

    fn allocate<'py>(
        &self,
        torch: &Bound<'py, PyModule>,
        slot: &Bound<'py, PyDict>,
        max_buckets: usize,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = torch.py();
        let dtype = self.dtype.bind(py);
        let device = self.device.bind(py);
        let key = ("packed-output", dtype, device);
        if let Some(slab) = slot.get_item(key)? {
            if slab.call_method0("numel")?.extract::<usize>()? >= self.size {
                return slab.call_method1("narrow", (0, 0, self.size));
            }
        }
        let kwargs = PyDict::new(py);
        kwargs.set_item("device", device)?;
        kwargs.set_item("dtype", dtype)?;
        let slab = torch.call_method("empty", (self.size,), Some(&kwargs))?;
        if slot.len() < max_buckets || slot.contains(key)? {
            slot.set_item(key, &slab)?;
        }
        Ok(slab)
    }

    fn pack(
        &mut self,
        torch: &Bound<'_, PyModule>,
        leaves: &Bound<'_, PyList>,
        slot: &Bound<'_, PyDict>,
        max_buckets: usize,
        reuse_storage: bool,
    ) -> PyResult<()> {
        let values = PyList::empty(torch.py());
        for span in &self.spans {
            let value = leaves
                .get_item(span.index)?
                .call_method0("detach")?
                .call_method1("reshape", (-1,))?;
            if value.call_method0("numel")?.extract::<usize>()? != span.count {
                return Err(PyValueError::new_err("source resized during snapshot"));
            }
            values.append(value)?;
        }
        let existing = if reuse_storage {
            self.existing(&values)?
        } else {
            None
        };
        let slab = if let Some(shared) = existing {
            shared
        } else {
            let slab = self.allocate(torch, slot, max_buckets)?;
            if values.len() == 1 {
                slab.call_method1("copy_", (values.get_item(0)?,))?;
            } else {
                let kw = PyDict::new(torch.py());
                kw.set_item("out", &slab)?;
                torch.call_method("cat", (values,), Some(&kw))?;
            }
            slab
        };
        self.views(&slab, leaves)?;
        self.slab = Some(slab.unbind());
        Ok(())
    }
}

fn opaque_tensor(
    value: &Bound<'_, PyAny>,
    tensor: &Bound<'_, PyAny>,
    depth: usize,
) -> PyResult<bool> {
    if depth > 64 {
        return Err(PyValueError::new_err("snapshot nesting limit exceeded"));
    }
    if depth > 0 && value.is_instance(tensor)? {
        return Ok(true);
    }
    let items = if let Ok(dict) = value.cast::<PyDict>() {
        dict.values().into_any()
    } else if value.is_instance_of::<PyList>() || value.is_instance_of::<PyTuple>() {
        value.clone()
    } else {
        return Ok(false);
    };
    for item in items.try_iter()? {
        if opaque_tensor(&item?, tensor, depth + 1)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// One forward's immutable layout. Packing swaps borrowed graph leaves for
/// owned slab views, and the copy operation rebuilds separate host views.
#[pyclass]
struct SnapshotPlan {
    leaves: Py<PyList>,
    spec: Py<PyAny>,
    groups: Vec<Group>,
    #[pyo3(get)]
    has_cuda: bool,
    packed: bool,
}

#[pymethods]
impl SnapshotPlan {
    #[new]
    fn new(payload: &Bound<'_, PyDict>) -> PyResult<Self> {
        rows::ordinary(payload)?;
        let py = payload.py();
        let torch = py.import("torch")?;
        let tensor = torch.getattr("Tensor")?;
        // Pytrees register exact types. An unregistered dict subclass would
        // otherwise appear as a single opaque leaf, losing tensor ownership.
        let root = if payload.is_exact_instance_of::<PyDict>() {
            payload.clone()
        } else {
            payload.copy()?
        };
        let flat = py
            .import("torch.utils._pytree")?
            .call_method1("tree_flatten", (root,))?;
        let leaves = flat.get_item(0)?.cast_into::<PyList>()?;
        let mut groups: Vec<Group> = Vec::new();
        let mut has_cuda = false;
        for (index, value) in leaves.iter().enumerate() {
            if !value.is_instance(&tensor)? {
                if opaque_tensor(&value, &tensor, 0)? {
                    return Err(PyValueError::new_err(
                        "unregistered pytree container hides a snapshot tensor",
                    ));
                }
                continue;
            }
            if !value.getattr("layout")?.is(&torch.getattr("strided")?)
                || value.getattr("is_quantized")?.is_truthy()?
            {
                return Err(PyValueError::new_err(
                    "rust_full requires dense unquantized snapshot tensors",
                ));
            }
            let dtype = value.getattr("dtype")?;
            let device = value.getattr("device")?;
            has_cuda |= device.getattr("type")?.eq("cuda")?;
            let mut found = false;
            for group in &mut groups {
                if dtype.is(group.dtype.bind(py)) && device.eq(group.device.bind(py))? {
                    group.append(index, &value)?;
                    found = true;
                    break;
                }
            }
            if !found {
                let mut group = Group {
                    dtype: dtype.unbind(),
                    device: device.unbind(),
                    spans: vec![],
                    size: 0,
                    slab: None,
                };
                group.append(index, &value)?;
                groups.push(group);
            }
        }
        Ok(Self {
            leaves: leaves.unbind(),
            spec: flat.get_item(1)?.unbind(),
            groups,
            has_cuda,
            packed: false,
        })
    }

    #[pyo3(signature=(slot, max_buckets, reuse_existing_storage=false))]
    fn pack<'py>(
        &mut self,
        py: Python<'py>,
        slot: &Bound<'py, PyDict>,
        max_buckets: usize,
        reuse_existing_storage: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        if self.packed {
            return Err(PyRuntimeError::new_err("snapshot plan already packed"));
        }
        self.packed = true;
        let torch = py.import("torch")?;
        let leaves = self.leaves.bind(py);
        for group in &mut self.groups {
            group.pack(&torch, leaves, slot, max_buckets, reuse_existing_storage)?;
        }
        py.import("torch.utils._pytree")?
            .call_method1("tree_unflatten", (leaves, self.spec.bind(py)))
    }

    fn copy_to_cpu<'py>(
        &self,
        py: Python<'py>,
        copy_tensor: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if !self.packed {
            return Err(PyRuntimeError::new_err("snapshot plan has not been packed"));
        }
        let leaves = self
            .leaves
            .bind(py)
            .call_method0("copy")?
            .cast_into::<PyList>()?;
        for group in &self.groups {
            group.copy_to_cpu(&leaves, copy_tensor)?;
        }
        py.import("torch.utils._pytree")?
            .call_method1("tree_unflatten", (leaves, self.spec.bind(py)))
    }
}

/// Consume the model's original copy groups, even if multiple slabs share a
/// dtype or somebody has replaced entries on the public mapping.
#[pyfunction]
fn copy_prepacked_output<'py>(
    leaves: &Bound<'py, PyList>,
    spec: &Bound<'py, PyAny>,
    groups: &Bound<'py, PyList>,
    copy_tensor: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = leaves.py();
    let out = leaves.call_method0("copy")?.cast_into::<PyList>()?;
    let mut visited = vec![false; leaves.len()];
    for entry in groups.iter() {
        let slab = entry.get_item(1)?;
        let mut group = Group {
            dtype: slab.getattr("dtype")?.unbind(),
            device: slab.getattr("device")?.unbind(),
            spans: vec![],
            size: 0,
            slab: Some(slab.unbind()),
        };
        for item in entry.get_item(0)?.try_iter()? {
            let index: usize = item?.extract()?;
            let leaf = leaves.get_item(index)?;
            if std::mem::replace(&mut visited[index], true) {
                return Err(PyValueError::new_err("duplicate producer snapshot index"));
            }
            group.append(index, &leaf)?;
        }
        // Producer slabs can include capacity after the final logical span.
        // A narrow view shares its allocation, including record_stream.
        let slab = group.slab.as_ref().unwrap().bind(py);
        let capacity = slab.call_method0("numel")?.extract::<usize>()?;
        if capacity < group.size {
            return Err(PyValueError::new_err(
                "producer slab shorter than its views",
            ));
        }
        if capacity > group.size {
            group.slab = Some(slab.call_method1("narrow", (0, 0, group.size))?.unbind());
        }
        group.copy_to_cpu(&out, copy_tensor)?;
    }
    py.import("torch.utils._pytree")?
        .call_method1("tree_unflatten", (out, spec))
}
