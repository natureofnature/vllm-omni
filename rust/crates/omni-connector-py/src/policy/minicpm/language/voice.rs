// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Resolve the supplied prompt's reference before the session default.
//! The optional prewarm's 60 s bound never truncates an actual handoff.

use super::*;

pub(super) type Reference<'py> = Option<(Bound<'py, PyAny>, i64)>;

pub(super) fn runtime<'py>(
    torch: Torch<'_, 'py>,
    duplex: &Bound<'py, PyAny>,
) -> PyResult<Reference<'py>> {
    let config = get(duplex, "runtime_config")?;
    let Ok(options) = config.cast::<PyDict>() else {
        return Ok(None);
    };
    if options.contains("ref_audio_path")? || options.contains("tts_ref_audio_path")? {
        return Err(PyValueError::new_err(
            "native duplex ref_audio_path is not accepted; resolve ref_audio in serving first",
        ));
    }
    let data = get(options, "ref_audio_data")?;
    if data.is_none() {
        return Ok(None);
    }
    if !data.is_instance_of::<PyString>() {
        return Err(PyTypeError::new_err(
            "native duplex ref_audio_data must be base64 pcm_f32le",
        ));
    }
    let format = get(options, "ref_audio_format")?;
    if format.is_truthy()? && !format.eq("pcm_f32le")? {
        return Err(PyValueError::new_err(
            "unsupported native duplex ref_audio_format",
        ));
    }
    let py = config.py();
    let kwargs = PyDict::new(py);
    kwargs.set_item("validate", true)?;
    let raw = match py
        .import("base64")?
        .call_method("b64decode", (data,), Some(&kwargs))
    {
        Err(error) if error.is_instance_of::<PyValueError>(py) => {
            return Err(PyValueError::new_err(
                "invalid native duplex ref_audio_data",
            ))
        }
        result => result?,
    };
    let bytes = raw.cast::<PyBytes>()?.as_bytes();
    if bytes.len() % 4 != 0 {
        return Err(PyValueError::new_err(
            "invalid native duplex ref_audio_data length",
        ));
    }
    let np = py.import("numpy")?;
    let pcm = np
        .call_method1("frombuffer", (raw, "<f4"))?
        .call_method1("astype", (np.getattr("float32")?,))?;
    let rate = get(options, "ref_audio_sample_rate_hz")?;
    let rate = if rate.is_truthy()? {
        py.import("builtins")?
            .call_method1("int", (rate,))?
            .extract()?
    } else {
        16000
    };
    Ok(Some((audio::float(torch, &pcm)?, rate)))
}

pub(super) struct Prompt<'py> {
    pub marker: Option<Bound<'py, PyAny>>,
    pub reference: Reference<'py>,
    pub media: Bound<'py, PyAny>,
}

impl<'py> Prompt<'py> {
    pub fn parse(torch: Torch<'_, 'py>, value: &Bound<'py, PyAny>) -> PyResult<Self> {
        let marker = if delta::mapping(value)? {
            let live = get(value, "minicpmo_live")?;
            delta::mapping(&live)?.then_some(live)
        } else {
            None
        };
        let media = if value.is_instance_of::<PyDict>() {
            get(value, "multi_modal_data")?
        } else {
            attr(value, "multi_modal_data")?
        };
        Ok(Self {
            marker,
            reference: audio::prompt_reference(torch, value)?,
            media,
        })
    }
}

pub(super) fn attach<'py>(
    buffer: &Bound<'py, PyDict>,
    wave: &Bound<'py, PyAny>,
    rate: i64,
) -> PyResult<()> {
    group(buffer, "codes")?.set_item("ref", audio::pack_minicpm_handoff(wave)?)?;
    group(buffer, "meta")?.set_item("ref_audio_sr", rate)
}
