// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Host views for model-owned row batches. Construct the complete map from
//! CPU metadata before the first copy. Device results, including first_audio,
//! are never read here: the runner's copy event guards the returned views.

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyInt, PyList, PySlice};

const MODULE: &str = "vllm_omni.model_executor.output_snapshot";

/// A packed snapshot is a dict for consumers, but a generic tree traversal
/// loses its row assignment and the late producer event.
pub(super) fn ordinary(data: &Bound<'_, PyDict>) -> PyResult<()> {
    if !data.is_exact_instance_of::<PyDict>()
        && data.is_instance(&data.py().import(MODULE)?.getattr("_SnapshotMapping")?)?
    {
        return Err(PyTypeError::new_err(
            "packed snapshot requires its own copy plan",
        ));
    }
    Ok(())
}

enum Layout {
    Indexed,
    Masked,
    Paired,
}

fn layout(payload: &Bound<'_, PyAny>) -> PyResult<Layout> {
    // A subclass may override copy_to_cpu; its inherited descriptor is not
    // sufficient evidence that it has the same shape or scatter semantics.
    let class = payload.get_type().getattr("__dict__")?;
    let tag = class.call_method1("get", ("_native_row_layout",))?;
    match tag.extract::<&str>() {
        Ok("indexed_codes") => Ok(Layout::Indexed),
        Ok("masked_codes") => Ok(Layout::Masked),
        Ok("paired_latents") => Ok(Layout::Paired),
        _ => Err(PyTypeError::new_err(
            "unsupported rust_full packed snapshot layout",
        )),
    }
}

fn partitioned(payload: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(payload.getattr("_partitioned")?.cast::<PyBool>()?.is_true())
}

/// Capture must reject unsupported subclasses before reserving a ring slot.
/// The producer event and possibly late-populated fields are read at copy.
#[pyfunction]
#[pyo3(signature = (payload, num_reqs=None))]
pub(super) fn row_snapshot_partitioned(
    payload: &Bound<'_, PyAny>,
    num_reqs: Option<usize>,
) -> PyResult<bool> {
    let kind = layout(payload)?;
    if num_reqs.is_some() {
        kind.rows(payload, num_reqs)?;
    }
    partitioned(payload)
}

impl Layout {
    fn rows(&self, payload: &Bound<'_, PyAny>, num_reqs: Option<usize>) -> PyResult<usize> {
        let n = match self {
            Self::Indexed => count(&payload.getattr("_num_reqs")?)?,
            Self::Masked => payload.getattr("_valid")?.cast::<PyList>()?.len(),
            Self::Paired => payload
                .getattr("_latent")?
                .getattr("shape")?
                .extract::<Vec<usize>>()?
                .first()
                .copied()
                .ok_or_else(|| PyValueError::new_err("snapshot needs a batch axis"))?,
        };
        if num_reqs.is_some_and(|expected| expected != n) {
            return Err(PyValueError::new_err(
                "Model-owned output snapshot does not match the request batch",
            ));
        }
        if n > 1 << 20 {
            return Err(PyValueError::new_err(
                "snapshot request count exceeds limit",
            ));
        }
        Ok(n)
    }
}

enum Key {
    Nested(&'static str, &'static str),
    Literal(String),
}

impl Key {
    fn flat(&self) -> String {
        match self {
            Self::Nested(group, key) => format!("{group}.{key}"),
            Self::Literal(key) => key.clone(),
        }
    }
    fn insert(&self, data: &Bound<'_, PyDict>, values: Bound<'_, PyList>) -> PyResult<()> {
        match self {
            Self::Literal(key) => data.set_item(key, values),
            Self::Nested(group, key) => {
                let section = PyDict::new(data.py());
                section.set_item(key, values)?;
                data.set_item(group, section)
            }
        }
    }
}

#[derive(Clone, Copy)]
enum Mode {
    Keep,
    Unbind,
}

struct Field<'py> {
    key: Key,
    tensor: Bound<'py, PyAny>,
    shape: Vec<usize>,
    // Inverse mapping: request index -> source row. Missing rows receive
    // an empty keepdim view. None means the whole batch is in request order.
    sources: Option<Vec<Option<usize>>>,
    mode: Mode,
    numpy: bool,
}

struct Plan<'py> {
    count: usize,
    partitioned: bool,
    fields: Vec<Field<'py>>,
}

fn count(value: &Bound<'_, PyAny>) -> PyResult<usize> {
    if !value.is_exact_instance_of::<PyInt>() {
        return Err(PyValueError::new_err("invalid snapshot row index or count"));
    }
    value
        .extract::<usize>()
        .map_err(|_| PyValueError::new_err("invalid snapshot row index or count"))
}

fn field<'py>(
    payload: &Bound<'py, PyAny>,
    name: &str,
    key: Key,
    expected: usize,
    rank: Option<usize>,
) -> PyResult<Field<'py>> {
    let tensor = payload.getattr(name)?;
    let torch = payload.py().import("torch")?;
    if !tensor.is_instance(&torch.getattr("Tensor")?)?
        || !tensor.getattr("layout")?.is(&torch.getattr("strided")?)
    {
        return Err(PyTypeError::new_err("expected a strided snapshot tensor"));
    }
    let shape = tensor.getattr("shape")?.extract::<Vec<usize>>()?;
    if shape.first() != Some(&expected) || rank.is_some_and(|r| shape.len() != r) {
        return Err(PyValueError::new_err(format!(
            "invalid snapshot field {name} shape or row count"
        )));
    }
    Ok(Field {
        tensor,
        shape,
        key,
        sources: None,
        mode: Mode::Keep,
        numpy: false,
    })
}

impl<'py> Plan<'py> {
    fn new(payload: &Bound<'py, PyAny>, num_reqs: Option<usize>) -> PyResult<Self> {
        let layout = layout(payload)?;
        let partitioned = partitioned(payload)?;
        let mut fields = Vec::with_capacity(2);
        let codes = Key::Nested("codes", "audio");
        let n = layout.rows(payload, num_reqs)?;
        match layout {
            Layout::Indexed => {
                let indices = payload.getattr("_decode_rows")?;
                let indices = indices.cast::<PyList>()?;
                let mut field_codes = field(payload, "_codes", codes, indices.len(), Some(2))?;
                let mut sources = vec![None; n];
                for (source, target) in indices.iter().enumerate() {
                    let index = count(&target)?;
                    let Some(slot) = sources.get_mut(index) else {
                        return Err(PyValueError::new_err("snapshot request row out of range"));
                    };
                    if slot.replace(source).is_some() {
                        return Err(PyValueError::new_err("duplicate snapshot request row"));
                    }
                }
                field_codes.sources = Some(sources);
                field_codes.numpy = partitioned;
                fields.push(field_codes);
                if !payload.getattr("_first_audio")?.is_none() {
                    let mut flags = field(
                        payload,
                        "_first_audio",
                        Key::Nested("meta", "first_audio"),
                        n,
                        Some(1),
                    )?;
                    flags.mode = Mode::Unbind;
                    fields.push(flags);
                }
            }
            Layout::Masked => {
                let valid = payload.getattr("_valid")?;
                let valid = valid.cast::<PyList>()?;
                let mut value = field(payload, "_frames", codes, n, Some(2))?;
                value.sources = Some(
                    valid
                        .iter()
                        .enumerate()
                        .map(|(i, v)| Ok(v.cast::<PyBool>()?.is_true().then_some(i)))
                        .collect::<PyResult<_>>()?,
                );
                fields.push(value);
            }
            Layout::Paired => {
                let (latent, flag) = payload.getattr("_keys")?.extract::<(String, String)>()?;
                if latent.is_empty() || flag.is_empty() || flag == latent {
                    return Err(PyValueError::new_err("invalid snapshot field keys"));
                }
                fields.push(field(payload, "_latent", Key::Literal(latent), n, None)?);
                fields.push(field(payload, "_emitted", Key::Literal(flag), n, None)?);
            }
        };
        Ok(Self {
            count: n,
            partitioned,
            fields,
        })
    }
}

// A NumPy round trip can rebase storage onto an interior pointer. Compare
// byte ranges, not object identity or just the storage's first address.
fn storage_span(value: &Bound<'_, PyAny>) -> PyResult<std::ops::Range<usize>> {
    let storage = value.call_method0("untyped_storage")?;
    let start = storage.call_method0("data_ptr")?.extract::<usize>()?;
    let bytes = storage.call_method0("nbytes")?.extract::<usize>()?;
    let end = start
        .checked_add(bytes)
        .ok_or_else(|| PyValueError::new_err("invalid snapshot storage span"))?;
    Ok(start..end)
}

impl<'py> Field<'py> {
    fn host(
        &self,
        copy: &Bound<'py, PyAny>,
        sources: &[std::ops::Range<usize>],
    ) -> PyResult<Bound<'py, PyAny>> {
        let mut host = copy.call1((&self.tensor,))?;
        if !host.getattr("device")?.getattr("type")?.eq("cpu")?
            || host.getattr("shape")?.extract::<Vec<usize>>()? != self.shape
            || !host.getattr("dtype")?.is(&self.tensor.getattr("dtype")?)
        {
            return Err(PyValueError::new_err(
                "snapshot copy changed shape, dtype or host device",
            ));
        }
        // No access, including clone, to asynchronous device results.
        if self.tensor.getattr("device")?.getattr("type")?.eq("cpu")? {
            let span = storage_span(&host)?;
            if sources
                .iter()
                .any(|s| s.start < span.end && span.start < s.end)
            {
                host = host.call_method0("detach")?.call_method0("clone")?;
            }
        }
        if self.numpy {
            host.call_method0("numpy")
        } else {
            Ok(host)
        }
    }

    fn row(&self, host: &Bound<'py, PyAny>, index: usize) -> PyResult<Bound<'py, PyAny>> {
        let source = self
            .sources
            .as_ref()
            .map_or(Some(index), |rows| rows[index]);
        let (start, end) = source.map_or((0, 0), |i| (i, i + 1));
        match self.mode {
            Mode::Keep => host.get_item(PySlice::new(host.py(), start as isize, end as isize, 1)),
            Mode::Unbind => host.get_item(index),
        }
    }
}

#[pyfunction]
#[pyo3(signature = (payload, copy_tensor, num_reqs=None))]
pub(super) fn copy_row_snapshot<'py>(
    payload: &Bound<'py, PyAny>,
    copy_tensor: &Bound<'py, PyAny>,
    num_reqs: Option<usize>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = payload.py();
    let plan = Plan::new(payload, num_reqs)?;
    let mut sources = Vec::new();
    for field in &plan.fields {
        if field.tensor.getattr("device")?.getattr("type")?.eq("cpu")? {
            sources.push(storage_span(&field.tensor)?);
        }
    }
    if plan.partitioned {
        let rows = PyList::new(py, (0..plan.count).map(|_| PyDict::new(py)))?;
        for field in plan.fields {
            let host = field.host(copy_tensor, &sources)?;
            let key = field.key.flat();
            for (index, row) in rows.iter().enumerate() {
                row.set_item(&key, field.row(&host, index)?)?;
            }
        }
        py.import(MODULE)?
            .getattr("RequestOutputSnapshot")?
            .call1((rows,))
    } else {
        let data = PyDict::new(py);
        for field in plan.fields {
            let host = field.host(copy_tensor, &sources)?;
            let values = PyList::empty(py);
            for index in 0..plan.count {
                values.append(field.row(&host, index)?)?;
            }
            field.key.insert(&data, values)?;
        }
        Ok(data.into_any())
    }
}
