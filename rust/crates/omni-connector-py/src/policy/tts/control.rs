// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Streaming chunk sizes. The adaptive controller changes the next target
//! only after a real emission. A late flush must include every unsent frame.

use super::*;
use std::time::Instant;

pub(super) struct Schedule {
    pub steady: usize,
    pub initial: usize,
    pub reference: usize,
    pub ramp: Vec<usize>,
    pub adaptive: bool,
    pub capacity: usize,
    minimum: usize,
    margin_ms: f64,
    divisor: usize,
    delta: usize,
    origin: Instant,
}

fn positive(extra: &Bound<'_, PyDict>, key: &str, default: usize) -> PyResult<usize> {
    let Some(value) = extra.get_item(key)? else {
        return Ok(default);
    };
    let n = extra
        .py()
        .import("builtins")?
        .getattr("int")?
        .call1((value,))?
        .extract::<isize>()?;
    if n < 1 {
        warning(extra.py(), &format!("{key} must be >= 1, clamping to 1"))?;
    }
    Ok(n.max(1) as usize)
}

impl Schedule {
    pub fn read(config: Config<'_, '_>) -> PyResult<Self> {
        let extra = config.extra;
        let steady = setting(extra, "codec_chunk_frames", 25)?;
        if steady == 0 {
            return Err(PyValueError::new_err("codec_chunk_frames must be positive"));
        }
        let left = setting(extra, "codec_left_context_frames", 25)?;
        let reference = setting(extra, "ref_code_context_frames", 0)?;
        let capacity = attr(&attr(config.vllm, "scheduler_config")?, "max_num_seqs")?
            .extract::<Option<usize>>()?
            .unwrap_or(1);
        let margin_ms = if let Some(v) = extra.get_item("codec_chunk_safety_margin_ms")? {
            extra
                .py()
                .import("builtins")?
                .getattr("float")?
                .call1((v,))?
                .extract::<f64>()?
        } else {
            50.0
        };
        if !margin_ms.is_finite() {
            return Err(PyValueError::new_err(
                "codec_chunk_safety_margin_ms must be finite",
            ));
        }
        let raw = get(extra, "codec_chunk_ramp")?;
        let ramp = parse_ramp(&raw).unwrap_or_default();
        if ramp.is_empty() && !raw.is_none() {
            warning(
                extra.py(),
                "invalid codec_chunk_ramp, using the fixed schedule",
            )?;
        } else if ramp.last().is_some_and(|last| *last != steady) {
            warning(
                extra.py(),
                "codec_chunk_ramp ends at a width different from codec_chunk_frames",
            )?;
        }
        let initial = setting(extra, "initial_codec_chunk_frames", 0)?;
        if initial > steady {
            warning(
                extra.py(),
                "initial_codec_chunk_frames exceeds codec_chunk_frames, clamping",
            )?;
        }
        Ok(Self {
            origin: Instant::now(),
            steady,
            initial: initial.min(steady),
            reference: if reference > 0 { reference } else { left },
            ramp,
            adaptive: get(extra, "codec_chunk_adaptive")?.is_truthy()?,
            capacity,
            minimum: positive(extra, "codec_chunk_min_frames", 2)?,
            margin_ms,
            divisor: positive(extra, "codec_chunk_ramp_divisor", 15)?,
            delta: positive(extra, "codec_chunk_ramp_delta_min", 2)?,
        })
    }

    /// Match the Python policy's nearest-even load bucket. Choices are powers
    /// of two strictly below steady, with one frame for tiny steady widths.
    pub fn dynamic(&self, active: usize) -> usize {
        let levels = self.steady.saturating_sub(1).max(1).ilog2();
        if levels == 0 {
            return 1;
        }
        let load = if self.capacity == 0 {
            0.0
        } else {
            (active as f64 / self.capacity as f64).min(1.0)
        };
        let power = (load * f64::from(levels - 1)).round_ties_even() as u32;
        2usize << power
    }

    pub fn now(&self) -> f64 {
        self.origin.elapsed().as_secs_f64()
    }

    pub fn target(
        &self,
        initial: usize,
        index: usize,
        controller: &mut Option<Controller>,
        now: f64,
    ) -> usize {
        if self.adaptive {
            if let Some(state) = controller {
                return state.next(self, now);
            }
        } else if !self.ramp.is_empty() {
            return self.ramp.get(index).copied().unwrap_or(self.steady);
        }
        if index == 0 && initial > 0 {
            initial
        } else {
            self.steady
        }
    }
}

pub(super) struct Controller {
    first: f64,
    last: f64,
    emitted: usize,
    target: usize,
    frame_ms: f64,
    steady: bool,
}

impl Controller {
    pub fn record(
        state: &mut Option<Self>,
        frames: usize,
        target: usize,
        decision_at: f64,
        now: f64,
    ) {
        let Some(s) = state else {
            *state = Some(Self {
                first: decision_at,
                last: now,
                emitted: frames,
                target,
                frame_ms: 0.0,
                steady: false,
            });
            return;
        };
        let measured = (now - s.last) * 1000.0 / frames as f64;
        s.frame_ms = if s.frame_ms == 0.0 {
            measured
        } else {
            0.3 * measured + 0.7 * s.frame_ms
        };
        s.emitted += frames;
        s.last = now;
        s.target = target;
    }

    fn next(&mut self, schedule: &Schedule, now: f64) -> usize {
        if self.steady {
            return schedule.steady;
        }
        let elapsed = (now - self.first) * 1000.0;
        let buffer = self.emitted as f64 * 80.0 - elapsed;
        if self.frame_ms > 0.0
            && buffer >= schedule.steady as f64 * self.frame_ms + schedule.margin_ms
        {
            self.steady = true;
            return schedule.steady;
        }
        let available = (buffer - schedule.margin_ms).max(0.0);
        let greedy = if self.frame_ms > 0.0 {
            (available / self.frame_ms) as usize
        } else {
            schedule.minimum
        };
        let growth = schedule
            .delta
            .max((self.frame_ms / schedule.divisor as f64) as usize);
        self.target
            .saturating_add(growth)
            .max(schedule.minimum)
            .max(greedy)
            .min(schedule.steady)
    }
}
