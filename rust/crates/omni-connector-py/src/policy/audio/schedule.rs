// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use super::*;

pub(super) fn width(extra: &Bound<'_, PyDict>, key: &str, default: usize) -> PyResult<usize> {
    let value = setting(extra, key, default)?;
    if value == 0 {
        return Err(PyValueError::new_err(format!("{key} must be positive")));
    }
    Ok(value)
}

pub(super) fn ramp(extra: &Bound<'_, PyDict>, default: &[usize]) -> PyResult<Vec<usize>> {
    let Some(value) = extra.get_item("codec_chunk_ramp")? else {
        return Ok(default.to_vec());
    };
    let values = if let Ok(text) = value.extract::<String>() {
        text.split(',')
            .map(|v| {
                v.trim()
                    .parse::<usize>()
                    .map_err(|_| PyValueError::new_err("invalid codec_chunk_ramp"))
            })
            .collect::<PyResult<Vec<_>>>()?
    } else {
        value
            .try_iter()?
            .map(|item| integer(&item?))
            .collect::<PyResult<Vec<_>>>()?
    };
    if values.contains(&0) {
        return Err(PyValueError::new_err(
            "codec_chunk_ramp must contain positive widths",
        ));
    }
    Ok(values)
}

pub(super) fn initial(
    request: &Bound<'_, PyAny>,
    default: usize,
    steady: usize,
) -> PyResult<usize> {
    let entries = attr(&attr(request, "additional_information")?, "entries")?;
    let values = attr(&get(&entries, "initial_codec_chunk_frames")?, "list_data")?;
    let width = if !values.is_none() && values.len()? == 1 {
        integer(&values.get_item(0)?)
            .map_err(|_| PyValueError::new_err("invalid initial_codec_chunk_frames"))?
    } else {
        default
    };
    Ok(width.min(steady))
}

pub(super) struct Backlog {
    capacity: usize,
    width: usize,
    threshold: f64,
    ready_min: usize,
}

impl Backlog {
    pub fn read(config: &Config<'_, '_>, steady: usize) -> PyResult<Option<Self>> {
        let extra = config.extra;
        let width = setting(extra, "fish_speech_backlog_codec_chunk_frames", 0)?;
        if width <= steady {
            return Ok(None);
        }
        let capacity = attr(&attr(config.vllm, "scheduler_config")?, "max_num_seqs")?
            .extract::<Option<usize>>()?
            .unwrap_or(1)
            .max(1);
        let threshold = match extra.get_item("fish_speech_backlog_load_threshold")? {
            Some(v) => extra
                .py()
                .import("builtins")?
                .getattr("float")?
                .call1((v,))
                .map_err(|_| PyValueError::new_err("invalid fish_speech_backlog_load_threshold"))?
                .extract::<f64>()?,
            None => 0.75,
        };
        if !threshold.is_finite() {
            return Err(PyValueError::new_err(
                "invalid fish_speech_backlog_load_threshold",
            ));
        }
        let default = capacity.min((capacity as f64 * threshold) as usize).max(2);
        let ready_min = setting(extra, "fish_speech_backlog_min_ready", default)?;
        Ok(Some(Self {
            capacity,
            width,
            threshold,
            ready_min,
        }))
    }

    pub fn target(&self, windows: &HashMap<String, Window>, steady: usize) -> usize {
        // Read after adding this step's newest frame. Ready means accumulated
        // frames, including the emitted prefix. The reference keeps finished
        // requests in code_prompt_token_ids until clear. Preserve those counts
        // here without retaining the closed windows' tensor data.
        let mut active = 0;
        let mut ready = 0;
        for window in windows.values() {
            active += usize::from(window.total() > 0);
            ready += usize::from(window.total() >= steady);
        }
        let load = (active as f64 / self.capacity as f64).min(1.0);
        if load < self.threshold || ready < self.ready_min {
            steady
        } else {
            self.width
        }
    }
}
