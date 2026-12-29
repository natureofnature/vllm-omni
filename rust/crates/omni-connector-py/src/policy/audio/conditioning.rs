// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Full-utterance semantic codes and decoder conditioning. The model input
//! owns compact CPU copies so upstream tensors may be reused immediately.

use super::*;
use pyo3::types::PyBool;

const STOP: i64 = 8193;
const BOS: i64 = 8192;
const MAX_SEMANTIC: i64 = 8191;
const MAX_GENERATED: usize = 1518;
const INDEX_REPLACE: &[&str] = &[
    "meta.use_gpt_latent",
    "meta.duration_factor",
    "meta.S_ref",
    "meta.ref_mel",
    "meta.style",
];

#[derive(Clone, Copy)]
enum Family {
    Confucius,
    Index,
}

struct Complete(Family, Py<PyModule>);

pub(in crate::policy) fn confucius(
    _: &str,
    config: Config<'_, '_>,
) -> PyResult<Box<dyn StagePolicy>> {
    Ok(Box::new(Complete(
        Family::Confucius,
        config.extra.py().import("torch")?.unbind(),
    )))
}

pub(in crate::policy) fn index(_: &str, config: Config<'_, '_>) -> PyResult<Box<dyn StagePolicy>> {
    Ok(Box::new(Complete(
        Family::Index,
        config.extra.py().import("torch")?.unbind(),
    )))
}

pub(in crate::policy) fn confucius_input() -> Box<dyn InputTransform> {
    Box::new(Family::Confucius)
}
pub(in crate::policy) fn index_input() -> Box<dyn InputTransform> {
    Box::new(Family::Index)
}

fn aborted(request: &Bound<'_, PyAny>) -> PyResult<bool> {
    if attr(request, "aborted")?
        .cast::<PyBool>()
        .is_ok_and(|v| v.is_true())
    {
        return Ok(true);
    }
    let status = attr(&attr(request, "status")?, "name")?
        .extract::<Option<String>>()?
        .unwrap_or_default();
    Ok(["ABORT", "CANCEL", "IGNORED", "ERROR"]
        .iter()
        .any(|word| status.contains(word)))
}

fn long<'py>(torch: Torch<'_, 'py>, values: &[i64]) -> PyResult<Bound<'py, PyAny>> {
    let options = PyDict::new(torch.0.py());
    options.set_item("dtype", torch.0.getattr("long")?)?;
    options.set_item("device", "cpu")?;
    torch.0.call_method("tensor", (values,), Some(&options))
}

fn owned<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    cpu(value)?
        .call_method0("clone")?
        .call_method0("contiguous")
}

fn condition<'py>(
    torch: Torch<'_, 'py>,
    step: &Step<'_, 'py>,
    result: &Bound<'py, PyDict>,
    keys: &[&str],
    label: &str,
) -> PyResult<()> {
    for key in keys {
        let value = field(step.output, "meta", key)?;
        if !torch.is_tensor(&value)? || numel(&value)? == 0 {
            return Err(PyValueError::new_err(format!(
                "{label} payload requires non-empty {key}"
            )));
        }
        result.set_item(key, owned(&value)?)?;
    }
    Ok(())
}

fn spoken(tokens: &[i64]) -> &[i64] {
    &tokens[..tokens
        .iter()
        .position(|&code| code == STOP)
        .unwrap_or(tokens.len())]
}

fn semantic<'py>(
    torch: Torch<'_, 'py>,
    step: &Step<'_, 'py>,
    packet: &Bound<'py, PyDict>,
) -> PyResult<()> {
    let ids = token_prefix(step)?;
    if ids.is_empty() {
        return Err(PyValueError::new_err(
            "Confucius4-TTS request has no completed output_token_ids",
        ));
    }
    let prefix = spoken(&ids);
    if prefix.len() >= MAX_GENERATED {
        let _=log(torch.0.py(),"warning",&format!("Confucius4-TTS used the whole {MAX_GENERATED}-token semantic budget without EOS, the audio is truncated. Split long text into shorter requests."));
    }
    let codes: Vec<_> = prefix
        .iter()
        .copied()
        .filter(|&id| id != BOS)
        .map(|id| id.min(MAX_SEMANTIC))
        .collect();
    packet.set_item("semantic_codes", long(torch, &codes)?)?;
    if codes.is_empty() {
        // Immediate EOS is a legal empty utterance and needs no conditioning.
        let _ = log(
            torch.0.py(),
            "warning",
            "Confucius4-TTS generated no semantic codes before EOS, returning empty audio.",
        );
        return Ok(());
    }
    condition(
        torch,
        step,
        packet,
        &["text_token_ids", "condition_vector", "ref_mel", "style"],
        "Confucius4-TTS",
    )
}

fn mel<'py>(
    torch: Torch<'_, 'py>,
    step: &Step<'_, 'py>,
    packet: &Bound<'py, PyDict>,
) -> PyResult<()> {
    let flag = field(step.output, "meta", "use_gpt_latent")?;
    if flag.is_none() {
        return Err(PyValueError::new_err(
            "IndexTTS payload is missing meta.use_gpt_latent",
        ));
    }
    let use_latent = flag.is_truthy()?;
    let mut latent = None;
    let ids = if use_latent {
        let codes = field(step.output, "codes", "mel")?;
        if !torch.is_tensor(&codes)? || numel(&codes)? == 0 {
            return Err(PyValueError::new_err(
                "IndexTTS payload is missing mel codes",
            ));
        }
        let raw = field(step.output, "hidden_states", "latent")?;
        if !torch.is_tensor(&raw)? || numel(&raw)? == 0 {
            return Err(PyValueError::new_err(
                "IndexTTS latent payload is missing hidden_states.latent",
            ));
        }
        let shape = raw.getattr("shape")?.extract::<Vec<usize>>()?;
        let normalized = if shape.len() < 2 {
            raw.call_method1("reshape", (1, -1))?
        } else {
            raw.call_method1("reshape", (-1, shape[shape.len() - 1]))?
        };
        if rows(&normalized)? != numel(&codes)? {
            return Err(PyValueError::new_err(format!(
                "IndexTTS mel/latent length mismatch: mel={} latent={}",
                numel(&codes)?,
                rows(&normalized)?
            )));
        }
        latent = Some(normalized);
        std::borrow::Cow::Owned(tokens(&cpu(&codes)?.call_method0("long")?)?)
    } else {
        let ids = token_prefix(step)?;
        if ids.is_empty() {
            return Err(PyValueError::new_err(
                "IndexTTS code-only payload has no completed output_token_ids",
            ));
        }
        ids
    };
    let prefix = spoken(&ids);
    if prefix.is_empty() {
        return Err(PyValueError::new_err(
            "full_payload produced zero non-stop mel codes",
        ));
    }
    packet.set_item(
        "mel_codes",
        long(torch, prefix)?.call_method1("unsqueeze", (0,))?,
    )?;
    packet.set_item("code_lens", long(torch, &[prefix.len() as i64])?)?;
    packet.set_item("use_gpt_latent", use_latent)?;
    if let Some(values) = latent {
        // Crop the matching latent rows before the host transfer.
        let clean = owned(&slice(&values, 0, prefix.len() as isize)?)?;
        packet.set_item("latent", clean.call_method1("unsqueeze", (0,))?)?;
    }
    let factor = field(step.output, "meta", "duration_factor")?;
    let duration = if factor.is_none() {
        1.0
    } else {
        factor
            .py()
            .import("builtins")?
            .getattr("float")?
            .call1((factor,))?
            .extract::<f64>()?
    };
    packet.set_item("duration_factor", duration)?;
    condition(
        torch,
        step,
        packet,
        &["S_ref", "ref_mel", "style"],
        "IndexTTS",
    )
}

impl StagePolicy for Complete {
    fn consumes_tokens(&self) -> bool {
        true
    }

    fn suppress_client(&self) -> bool {
        matches!(self.0, Family::Index)
    }

    fn replace_keys(&self) -> &'static [&'static str] {
        match self.0 {
            Family::Index => INDEX_REPLACE,
            Family::Confucius => &[],
        }
    }

    fn build<'py>(&mut self, step: Step<'_, 'py>) -> PyResult<Payload<'py>> {
        if matches!(self.0, Family::Index) && aborted(step.request)? {
            return Ok(None);
        }
        if !step.output.is_instance_of::<PyDict>() {
            return Err(PyValueError::new_err("Stage 0 payload must be a dict"));
        }
        let py = step.output.py();
        let torch = Torch(self.1.bind(py));
        let result = PyDict::new(py);
        match self.0 {
            Family::Index => mel(torch, &step, &result)?,
            Family::Confucius => semantic(torch, &step, &result)?,
        }
        let seed = attr(&attr(step.request, "sampling_params")?, "seed")?;
        if !seed.is_none() {
            result.set_item(
                "seed",
                py.import("builtins")?.getattr("int")?.call1((seed,))?,
            )?;
        }
        Ok(Some(result))
    }
}

impl InputTransform for Family {
    fn transform<'py>(
        &mut self,
        sources: &Bound<'py, PyAny>,
        _: Option<&Bound<'py, PyAny>>,
        _: bool,
        _: Option<usize>,
    ) -> PyResult<Bound<'py, PyList>> {
        let result = PyList::empty(sources.py());
        for item in sources.try_iter()? {
            let output = item?;
            if output.getattr("finished")?.is_truthy()?
                && !(matches!(self, Family::Index) && aborted(&output)?)
            {
                result.append(placeholder(sources.py(), 1)?)?;
            }
        }
        Ok(result)
    }
}
