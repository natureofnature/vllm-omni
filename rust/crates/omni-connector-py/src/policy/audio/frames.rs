// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use super::*;

fn bounds(rows: &Bound<'_, PyAny>, limit: i64, message: &str) -> PyResult<()> {
    if rows
        .call_method1("lt", (0,))?
        .call_method0("any")?
        .is_truthy()?
        || rows
            .call_method1("ge", (limit,))?
            .call_method0("any")?
            .is_truthy()?
    {
        return Err(PyValueError::new_err(message.to_owned()));
    }
    Ok(())
}

pub(super) fn liquid<'py>(
    torch: Torch<'_, 'py>,
    output: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let audio = field(output, "codes", "audio")?;
    if audio.is_none() {
        return Ok(None);
    }
    // Published snapshots already own CPU bytes. Direct replay can also
    // supply device tensors, so normalize before validating or retaining rows.
    let rows = cpu(&torch.0.call_method1("as_tensor", (audio,))?)?
        .call_method0("long")?
        .call_method1("reshape", (-1, 12))?;
    if numel(&rows)? == 0 {
        return Ok(None);
    }
    bounds(
        &rows,
        2016,
        "LiquidCodec payload contains an invalid or terminal audio code",
    )?;
    Ok(Some(rows))
}

pub(super) fn breeze<'py>(output: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
    let audio = field(output, "codes", "audio")?;
    if audio.is_none() || numel(&audio)? == 0 {
        return Ok(None);
    }
    if !audio.getattr("ndim")?.eq(2)? || !audio.call_method1("size", (1,))?.eq(16)? {
        return Err(PyValueError::new_err(
            "Breeze codec payload must have shape (frames, 16)",
        ));
    }
    let rows = cpu(&audio)?.call_method0("long")?;
    bounds(
        &rows,
        2048,
        "Breeze codec payload contains a reserved or invalid code",
    )?;
    Ok(Some(rows))
}

pub(super) fn fish_omni<'py>(
    torch: Torch<'_, 'py>,
    output: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    // Column 0 is the AR semantic id. Only semantic rows carry DAC codes,
    // and the id itself must never reach the decoder.
    let audio = field(output, "codes", "audio")?;
    if !torch.is_tensor(&audio)? || numel(&audio)? == 0 {
        return Ok(None);
    }
    let width = audio.call_method1("size", (-1,))?.extract::<isize>()?;
    let rows = cpu(&audio)?.call_method1("reshape", (-1, width))?;
    let main = rows.call_method1("select", (1, 0))?;
    let mask = main
        .call_method1("ge", (248099,))?
        .call_method1("logical_and", (main.call_method1("lt", (248099 + 4096,))?,))?;
    Ok(Some(
        rows.get_item(mask)?
            .call_method1("narrow", (1, 1, width - 1))?
            .call_method0("long")?,
    ))
}

pub(super) fn voxtral<'py>(
    torch: Torch<'_, 'py>,
    output: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let mut audio = field(output, "codes", "audio")?;
    if audio.is_instance_of::<PyList>() && !audio.is_empty()? {
        audio = audio.get_item(-1)?;
    }
    if !torch.is_tensor(&audio)? || numel(&audio)? == 0 {
        return Ok(None);
    }
    Ok(Some(
        cpu(&audio)?.call_method0("long")?.call_method0("flatten")?,
    ))
}

pub(super) fn last<'py>(
    torch: Torch<'_, 'py>,
    output: &Bound<'py, PyAny>,
    fish: bool,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let codes = get(output, "codes")?;
    let (audio, valid) = if !codes.is_none() && codes.contains("audio")? {
        (
            get(&codes, "audio")?,
            field(output, "meta", "codec_frame_valid")?,
        )
    } else {
        (
            get(output, "audio_codes")?,
            get(output, "audio_code_valid")?,
        )
    };
    if !torch.is_tensor(&audio)? || numel(&audio)? == 0 {
        return Ok(None);
    }
    let ndim = audio.getattr("ndim")?.extract::<usize>()?;
    let frame = match ndim {
        1 => audio,
        2 => audio.get_item(-1)?,
        _ => {
            return Err(PyValueError::new_err(format!(
                "Invalid audio_codes shape for {} async_chunk: {}",
                if fish { "Fish Speech" } else { "Audio8 TTS" },
                audio.getattr("shape")?
            )))
        }
    };
    let keep = if fish && ndim == 1 {
        true
    } else if torch.is_tensor(&valid)? && numel(&valid)? != 0 {
        valid
            .call_method1("reshape", (-1,))?
            .get_item(-1)?
            .is_truthy()?
    } else if !fish && torch.is_tensor(&valid)? {
        false
    } else if !valid.is_none() {
        valid.is_truthy()?
    } else {
        ndim == 1 || frame.call_method0("any")?.is_truthy()?
    };
    if !keep {
        return Ok(None);
    }
    Ok(Some(
        cpu(&frame)?
            .call_method0("long")?
            .call_method1("reshape", (-1,))?,
    ))
}
