// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! A model may encode several groups before one forward. Attach each
//! source prior to the exact view retained by EncoderCache rather than a
//! shared "last embed" slot. The cache already owns eviction and dedup.
use super::*;
use pyo3::types::PyBytes;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

#[pyclass(frozen)]
struct Prior {
    image: OnceLock<String>,
    grid: (usize, usize),
    tokens: Py<PyAny>,
    fingerprint: [u8; 32],
}

pub(super) fn fingerprint(row: &Bound<'_, PyAny>) -> PyResult<[u8; 32]> {
    if !row
        .getattr("dtype")?
        .eq(row.py().import("torch")?.getattr("long")?)?
    {
        return Err(bad("GLM image priors must use int64"));
    }
    let bytes = row
        .call_method0("cpu")?
        .call_method0("numpy")?
        .call_method0("tobytes")?;
    let raw = bytes.cast::<PyBytes>()?.as_bytes();
    Ok(row.py().detach(|| Sha256::digest(raw).into()))
}

/// A VQ grid and its token digest do not identify the pixels that the
/// diffusion VAE will consume. Bind both in order, across yield/resume.
pub(super) fn pixels(
    images: &Bound<'_, PyAny>,
    grids: &[[usize; 2]],
    priors: &[[u8; 32]],
) -> PyResult<Vec<Vec<u8>>> {
    let py = images.py();
    let list = images.cast::<PyList>().ok();
    if list.map_or(1, |rows| rows.len()) != grids.len() || priors.len() != grids.len() {
        return Err(bad("different GLM source and grid counts"));
    }
    grids
        .iter()
        .enumerate()
        .map(|(i, [h, w])| {
            let image = match list {
                Some(rows) => rows.get_item(i)?,
                None => images.clone(),
            };
            let mut digest = Sha256::new();
            if !image.is_instance(&py.import("PIL.Image")?.getattr("Image")?)?
                || !image.getattr("mode")?.eq("RGB")?
                || !get(&image.getattr("info")?, "transparency")?.is_none()
            {
                return Err(bad(
                    "native GLM requires opaque RGB pixels after preparation",
                ));
            }
            digest.update(format!(
                "GLM:{}:{i}:{h}:{w}:{}:",
                grids.len(),
                image.getattr("size")?
            ));
            let prior_len = length(*h, *w)?;
            digest.update(format!("RGB8:int64:{prior_len}:{}:", prior_len as u128 * 8));
            digest.update(priors[i]);
            let data = image.call_method0("tobytes")?;
            let bytes = data.cast::<PyBytes>()?.as_bytes();
            digest.update((bytes.len() as u64).to_be_bytes());
            Ok(py.detach(move || digest.chain_update(bytes).finalize().to_vec()))
        })
        .collect()
}

pub(super) fn length(h: usize, w: usize) -> PyResult<usize> {
    h.checked_mul(w)
        .and_then(|n| n.checked_mul(4))
        .filter(|n| *n > 0)
        .ok_or_else(|| bad("invalid GLM source image grid"))
}

fn stream(value: &str) -> PyResult<[u8; 16]> {
    if value.len() != 32
        || value.as_bytes()[12] != b'4'
        || !matches!(value.as_bytes()[16], b'8' | b'9' | b'a' | b'b')
    {
        return Err(bad("invalid GLM image epoch"));
    }
    Ok(u128::from_str_radix(value, 16)
        .map_err(|_| bad("invalid GLM image epoch"))?
        .to_be_bytes())
}

#[derive(Clone, PartialEq)]
struct Emitted {
    key: String,
    offset: usize,
    grid: (usize, usize),
    fingerprint: [u8; 32],
}

#[derive(Clone)]
struct Admission {
    epoch: [u8; 16],
    emitted: HashMap<usize, Emitted>,
}

#[pyclass(frozen, module = "_omni_shm")]
#[derive(Default)]
pub(in crate::policy) struct GlmImagePriors {
    active: Mutex<HashMap<String, Admission>>,
}

#[pymethods]
impl GlmImagePriors {
    #[staticmethod]
    #[pyo3(signature=(prompt,sampling,original=None))]
    pub(super) fn sizes(
        prompt: &Bound<'_, PyDict>,
        sampling: &Bound<'_, PyAny>,
        original: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<(usize, usize)>> {
        let result = validate(prompt, sampling)?;
        if let Some(original) = original {
            // A resumed request also carries the original AR prompt. It
            // retains edit intent even if the whole image block was lost.
            match source_images(original)? {
                None if result.is_empty() => {}
                Some(source) if !result.is_empty() => {
                    let extra = get(prompt, "extra")?;
                    let grids = get(&extra, "prior_image_grids")?.extract::<Vec<[usize; 2]>>()?;
                    let digests =
                        get(&extra, "prior_image_fingerprints")?.extract::<Vec<[u8; 32]>>()?;
                    if pixels(&source, &grids, &digests)?
                        != get(&extra, "source_image_fingerprints")?.extract::<Vec<Vec<u8>>>()?
                    {
                        return Err(bad("GLM resumed images differ from original prompt"));
                    }
                }
                _ => return Err(bad("GLM image editing intent changed")),
            }
        }
        Ok(result)
    }

    fn step(&self, scheduled: &Bound<'_, PyAny>) -> PyResult<()> {
        // Preemption may re-run the encoder from token zero, retaining
        // the original admission and its already accumulated output.
        let mut retired = Vec::new();
        for field in ["finished_req_ids", "discarded_req_ids"] {
            let ids = attr(scheduled, field)?;
            if !ids.is_none() {
                for id in ids.try_iter()? {
                    retired.push(id?.extract::<String>()?);
                }
            }
        }
        let rows = scheduled.getattr("scheduled_new_reqs")?;
        let scheduled_tokens = attr(scheduled, "num_scheduled_tokens")?;
        if rows.len()? > 1 || (!scheduled_tokens.is_none() && scheduled_tokens.len()? > 1) {
            return Err(bad("native GLM requires one request per AR step"));
        }
        let incoming = if !rows.is_empty()? {
            let row = rows.get_item(0)?;
            let request = row.getattr("req_id")?.extract::<String>()?;
            let epoch = attr(&row, "external_req_id")?
                .extract::<&str>()
                .ok()
                .and_then(|id| stream(id).ok());
            Some((request, epoch))
        } else {
            None
        };
        let mut active = self.active.lock().unwrap();
        for request in retired {
            active.remove(&request);
        }
        if let Some((request, epoch)) = incoming {
            if let Some(epoch) = epoch {
                if active
                    .get(&request)
                    .is_none_or(|entry| entry.epoch != epoch)
                {
                    active.insert(
                        request,
                        Admission {
                            epoch,
                            emitted: HashMap::new(),
                        },
                    );
                }
            } else {
                // collect will issue the normal per-request failure marker.
                active.remove(&request);
            }
        }
        Ok(())
    }

    /// image_grid_thw has only encoder features. The model adds its
    /// target to a separate mrope_image_grid_thw for position encoding.
    fn attach<'py>(
        &self,
        embeddings: &Bound<'py, PyList>,
        priors: &Bound<'py, PyList>,
        grid: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let mut views = Vec::with_capacity(embeddings.len());
        let dims = grid.call_method0("tolist")?.extract::<Vec<[usize; 3]>>()?;
        if embeddings.len() != dims.len() || priors.len() != dims.len() {
            return Err(bad("different GLM embedding, prior and grid counts"));
        }
        for (i, [time, h, w]) in dims.into_iter().enumerate() {
            let view = embeddings.get_item(i)?.call_method0("detach")?;
            let tokens = priors
                .get_item(i)?
                .call_method0("detach")?
                .call_method0("cpu")?
                .call_method0("contiguous")?;
            let n = length(h, w)?;
            if time != 1
                || view.len()? != n / 4
                || tokens.getattr("ndim")?.extract::<usize>()? != 1
                || tokens.len()? != n
            {
                return Err(bad("GLM encoder output does not match its source grid"));
            }
            let tag = Py::new(
                view.py(),
                Prior {
                    image: OnceLock::new(),
                    grid: (h, w),
                    fingerprint: fingerprint(&tokens)?,
                    tokens: tokens.unbind(),
                },
            )?;
            view.setattr("_omni_glm_prior", tag)?;
            views.push(view);
        }
        PyTuple::new(grid.py(), views)
    }

    /// Snapshot only images whose first position belongs to this step.
    /// Decode steps and text-only rows cannot inherit a neighbouring prior.
    #[pyo3(signature=(cache,batch,raw=None))]
    fn collect<'py>(
        &self,
        cache: &Bound<'py, PyAny>,
        batch: &Bound<'py, PyAny>,
        raw: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        let py = batch.py();
        let torch = py.import("torch")?;
        let data = self.rows(cache, batch, raw, &torch);
        let fields = match data {
            Ok(Some((tokens, frames))) => {
                let ids = PyDict::new(py);
                ids.set_item("prior_image", tokens)?;
                ids.set_item("prior_frames", frames)?;
                ids
            }
            Ok(None) => return Ok(None),
            Err(error) => {
                // The model has executed. Fail this request at the normal
                // prompt handoff instead of killing the runner or guessing
                // a different image association.
                warning(py, &format!("Invalid GLM image prior ownership: {error}"))?;
                let ids = PyDict::new(py);
                ids.set_item(
                    "prior_frames",
                    torch.call_method1("tensor", (vec![vec![0; 51]],))?,
                )?;
                ids
            }
        };
        let out = PyDict::new(py);
        out.set_item("ids", fields)?;
        Ok(Some(out))
    }
}

type PriorBatch<'py> = (Bound<'py, PyAny>, Bound<'py, PyAny>);

impl GlmImagePriors {
    fn rows<'py>(
        &self,
        cache: &Bound<'py, PyAny>,
        batch: &Bound<'py, PyAny>,
        raw: Option<&Bound<'py, PyAny>>,
        torch: &Bound<'py, PyModule>,
    ) -> PyResult<Option<PriorBatch<'py>>> {
        let req_ids = batch.getattr("req_ids")?.extract::<Vec<String>>()?;
        if req_ids.len() != 1 || raw.is_some_and(|r| r.is_truthy().unwrap_or(true)) {
            return Err(bad("ambiguous GLM prior ownership"));
        }
        let active = self
            .active
            .lock()
            .unwrap()
            .get(&req_ids[0])
            .cloned()
            .ok_or_else(|| bad("unbound GLM image row"))?;
        let Some(features) = cache
            .getattr("mm_features")?
            .cast_into::<PyDict>()?
            .get_item(&req_ids[0])?
        else {
            return Ok(None);
        };
        let encoded = cache.getattr("encoder_outputs")?.cast_into::<PyDict>()?;
        let start = batch
            .getattr("num_computed_tokens_np")?
            .get_item(0)?
            .extract::<usize>()?;
        let count = batch
            .getattr("num_scheduled_tokens")?
            .get_item(0)?
            .extract::<usize>()?;
        let mut frames = Vec::new();
        let mut emitted = Vec::new();
        let tokens = PyList::empty(batch.py());
        let mut ordinal = 0;
        for row in features.try_iter()? {
            let feature = row?;
            if !feature.getattr("modality")?.eq("image")? {
                continue;
            }
            let index = ordinal;
            ordinal += 1;
            let offset = feature
                .getattr("mm_position")?
                .getattr("offset")?
                .extract::<usize>()?;
            if offset < start || offset >= start.saturating_add(count) {
                continue;
            }
            let key = feature.getattr("identifier")?.extract::<String>()?;
            let embedding = encoded
                .get_item(&key)?
                .ok_or_else(|| bad("missing GLM encoder output"))?;
            let tag = embedding.getattr("_omni_glm_prior")?.cast_into::<Prior>()?;
            let cached = tag.get();
            if cached.image.get_or_init(|| key.clone()) != &key {
                return Err(bad("mismatched GLM encoder cache entry"));
            }
            let (h, w) = cached.grid;
            let length = feature
                .getattr("mm_position")?
                .getattr("length")?
                .extract::<usize>()?;
            if h * w != length {
                return Err(bad("GLM encoder span differs from source grid"));
            }
            let data = attr(&feature, "data")?;
            if !data.is_none() {
                let expected = data
                    .get_item("image_grid_thw")?
                    .getattr("data")?
                    .call_method0("tolist")?
                    .extract::<[usize; 3]>()?;
                if expected != [1, h, w] {
                    return Err(bad("GLM source grid belongs to a different image"));
                }
            }
            let witness = Emitted {
                key,
                offset,
                grid: cached.grid,
                fingerprint: cached.fingerprint,
            };
            if let Some(previous) = active.emitted.get(&index) {
                if previous != &witness {
                    return Err(bad("GLM image changed across preemption"));
                }
            } else {
                emitted.push((index, witness));
            }
            // An in-flight frame can be discarded by the scheduler after
            // capture. Always include a recomputed prior. The receiving
            // side knows which snapshots the scheduler actually retained.
            let mut frame = vec![index, h, w];
            frame.extend(active.epoch.map(usize::from));
            frame.extend(cached.fingerprint.map(usize::from));
            frames.push(frame);
            tokens.append(cached.tokens.bind(batch.py()))?;
        }
        if frames.is_empty() {
            return Ok(None);
        }
        let result = (
            torch.call_method1("cat", (tokens,))?,
            torch.call_method1("tensor", (frames,))?,
        );
        let mut state = self.active.lock().unwrap();
        let row = state
            .get_mut(&req_ids[0])
            .filter(|row| row.epoch == active.epoch)
            .ok_or_else(|| bad("GLM image admission changed during snapshot"))?;
        row.emitted.extend(emitted);
        Ok(Some(result))
    }
}

pub(super) struct Manifest<'py> {
    pub grids: Vec<[usize; 2]>,
    pub fingerprints: Vec<[u8; 32]>,
    pub priors: Vec<Bound<'py, PyAny>>,
}

pub(super) fn check_frames<'py>(
    frames: &Bound<'py, PyAny>,
    token: &Bound<'py, PyAny>,
    wire: &str,
    n: usize,
) -> PyResult<Manifest<'py>> {
    let rows = frames
        .call_method0("tolist")?
        .extract::<Vec<Vec<usize>>>()?;
    let epoch = stream(wire)?.map(usize::from);
    if rows.len() < n || n == 0 {
        return Err(bad("wrong GLM image count"));
    }
    let mut total = 0usize;
    let mut grids = Vec::new();
    let mut fingerprints = Vec::new();
    let mut priors = Vec::new();
    for row in rows {
        if row.len() != 51 || row[0] > priors.len() || row[0] >= n || row[3..19] != epoch {
            return Err(bad("wrong GLM image epoch or source position"));
        }
        let part = token.call_method1("narrow", (0, total, length(row[1], row[2])?))?;
        let digest = fingerprint(&part)?;
        if digest.map(usize::from) != row[19..] {
            return Err(bad("GLM prior does not match the encoded source"));
        }
        total = total
            .checked_add(length(row[1], row[2])?)
            .ok_or_else(|| bad("GLM image sizes overflow"))?;
        let grid = [row[1], row[2]];
        let index = row[0];
        if index == priors.len() {
            grids.push(grid);
            fingerprints.push(digest);
            priors.push(part);
        } else if grids[index] != grid || fingerprints[index] != digest {
            return Err(bad("conflicting recomputed GLM prior"));
        }
    }
    if priors.len() != n || token.getattr("ndim")?.extract::<usize>()? != 1 || token.len()? != total
    {
        return Err(bad("GLM prior tensors do not match source grids"));
    }
    Ok(Manifest {
        grids,
        fingerprints,
        priors,
    })
}

/// The vision preprocessor can resize the source independently of the
/// requested output. Each VQ cell produced a 2 by 2 group of DiT tokens.
pub(in crate::policy) fn validate(
    prompt: &Bound<'_, PyDict>,
    sampling: &Bound<'_, PyAny>,
) -> PyResult<Vec<(usize, usize)>> {
    let override_values = attr(sampling, "extra_args")?;
    if mapping(&override_values)?
        && ["prior_token_ids", "prior_token_image_ids"]
            .iter()
            .any(|key| override_values.contains(*key).unwrap_or(true))
    {
        return Err(bad(
            "native GLM priors cannot be overridden by sampling parameters",
        ));
    }
    let extra = get(prompt, "extra")?;
    let media = get(prompt, "multi_modal_data")?;
    if mapping(&media)? && (!get(&media, "img2img")?.is_none() || !get(&media, "images")?.is_none())
    {
        return Err(bad("ambiguous GLM image aliases"));
    }
    let images = get(&media, "image")?;
    let grids = get(&extra, "prior_image_grids")?;
    let priors = get(&extra, "prior_token_image_ids")?;
    let fingerprints = get(&extra, "prior_image_fingerprints")?;
    let sources = get(&extra, "source_image_fingerprints")?;
    if images.is_none()
        && grids.is_none()
        && priors.is_none()
        && fingerprints.is_none()
        && sources.is_none()
    {
        return Ok(Vec::new());
    }
    if images.is_none()
        || grids.is_none()
        || priors.is_none()
        || fingerprints.is_none()
        || sources.is_none()
    {
        return Err(bad("missing GLM image or prior"));
    }
    let count = images.cast::<PyList>().map_or(1, |v| v.len());
    let dims = grids.extract::<Vec<[usize; 2]>>()?;
    let digests = fingerprints.extract::<Vec<[u8; 32]>>()?;
    if sources.extract::<Vec<Vec<u8>>>()? != pixels(&images, &dims, &digests)? {
        return Err(bad("GLM source image ordering or pixels changed"));
    }
    if count == 0 || dims.len() != count || priors.len()? != count || digests.len() != count {
        return Err(bad("different GLM source image and prior counts"));
    }
    let mut sizes = Vec::new();
    for (idx, [h, w]) in dims.into_iter().enumerate() {
        let row = priors.get_item(idx)?;
        if row.getattr("ndim")?.extract::<usize>()? != 1 || row.len()? != length(h, w)? {
            return Err(bad("GLM prior length does not match source image grid"));
        }
        if fingerprint(&row)? != digests[idx] {
            return Err(bad("GLM prior ordering or contents changed"));
        }
        sizes.push((
            h.checked_mul(32).ok_or_else(|| bad("invalid GLM grid"))?,
            w.checked_mul(32).ok_or_else(|| bad("invalid GLM grid"))?,
        ));
    }
    Ok(sizes)
}
