// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use super::*;
use schedule::{initial, ramp, width, Backlog};

enum Family {
    Liquid,
    Breeze {
        initial: usize,
        ramp: Vec<usize>,
    },
    FishOmni {
        ramp: Vec<usize>,
    },
    Voxtral {
        first: usize,
    },
    Audio8 {
        initial: usize,
    },
    FishSpeech {
        initial: usize,
        single: bool,
        matrix: bool,
        backlog: Option<Backlog>,
    },
}

struct Codec {
    family: Family,
    steady: usize,
    left: usize,
    torch: Py<PyModule>,
    windows: HashMap<String, Window>,
}

fn codec(
    config: Config<'_, '_>,
    family: Family,
    steady: usize,
    left: usize,
) -> PyResult<Box<dyn StagePolicy>> {
    Ok(Box::new(Codec {
        family,
        steady,
        left,
        torch: config.extra.py().import("torch")?.unbind(),
        windows: HashMap::new(),
    }))
}

pub(in crate::policy) fn liquid(_: &str, config: Config<'_, '_>) -> PyResult<Box<dyn StagePolicy>> {
    codec(config, Family::Liquid, 4, 0)
}

pub(in crate::policy) fn breeze(_: &str, config: Config<'_, '_>) -> PyResult<Box<dyn StagePolicy>> {
    let extra = config.extra;
    let family = Family::Breeze {
        initial: width(extra, "initial_codec_chunk_frames", 1)?,
        ramp: ramp(extra, &[])?,
    };
    codec(config, family, width(extra, "codec_chunk_frames", 5)?, 0)
}

pub(in crate::policy) fn fish_omni(
    _: &str,
    config: Config<'_, '_>,
) -> PyResult<Box<dyn StagePolicy>> {
    let extra = config.extra;
    let family = Family::FishOmni {
        ramp: ramp(extra, &[6, 8, 12, 16, 24, 32])?,
    };
    codec(
        config,
        family,
        width(extra, "codec_chunk_frames", 64)?,
        setting(extra, "codec_left_context_frames", 32)?,
    )
}

pub(in crate::policy) fn voxtral(
    _: &str,
    config: Config<'_, '_>,
) -> PyResult<Box<dyn StagePolicy>> {
    let extra = config.extra;
    let family = Family::Voxtral {
        first: width(extra, "codec_chunk_frames_at_begin", 5)?,
    };
    codec(
        config,
        family,
        width(extra, "codec_chunk_frames", 25)?,
        setting(extra, "codec_left_context_frames", 25)?,
    )
}

pub(in crate::policy) fn audio8(_: &str, config: Config<'_, '_>) -> PyResult<Box<dyn StagePolicy>> {
    let extra = config.extra;
    let family = Family::Audio8 {
        initial: setting(extra, "initial_codec_chunk_frames", 0)?,
    };
    codec(
        config,
        family,
        width(extra, "codec_chunk_frames", 25)?,
        setting(extra, "codec_left_context_frames", 25)?,
    )
}

pub(in crate::policy) fn fish_speech(
    _: &str,
    config: Config<'_, '_>,
) -> PyResult<Box<dyn StagePolicy>> {
    let extra = config.extra;
    let steady = width(extra, "codec_chunk_frames", 25)?;
    let family = Family::FishSpeech {
        initial: setting(extra, "initial_codec_chunk_frames", 0)?,
        single: get(extra, "fish_speech_single_initial_chunk")?.is_truthy()?,
        matrix: get(extra, "fish_speech_tensor_codes")?.is_truthy()?,
        backlog: Backlog::read(&config, steady)?,
    };
    codec(
        config,
        family,
        steady,
        setting(extra, "codec_left_context_frames", 25)?,
    )
}

impl Family {
    fn append<'py>(
        &self,
        torch: Torch<'_, 'py>,
        window: &mut Window,
        output: &Bound<'py, PyAny>,
    ) -> PyResult<()> {
        let rows = match self {
            Self::Liquid => frames::liquid(torch, output)?,
            Self::Breeze { .. } => frames::breeze(output)?,
            Self::FishOmni { .. } => frames::fish_omni(torch, output)?,
            _ => {
                let frame = match self {
                    Self::Voxtral { .. } => frames::voxtral(torch, output)?,
                    _ => frames::last(torch, output, matches!(self, Self::FishSpeech { .. }))?,
                };
                if let Some(frame) = frame {
                    window.push(frame);
                }
                return Ok(());
            }
        };
        if let Some(rows) = rows {
            window.extend(&rows)?;
        }
        Ok(())
    }

    fn target(
        &self,
        request: &Bound<'_, PyAny>,
        window: &Window,
        steady: usize,
        busy: usize,
    ) -> PyResult<usize> {
        let width = match self {
            Self::Liquid => steady,
            Self::Breeze { initial, ramp } => ramp
                .get(window.sequence)
                .copied()
                .unwrap_or(if window.sent == 0 { *initial } else { steady }),
            Self::FishOmni { ramp } => ramp.get(window.sequence).copied().unwrap_or(steady),
            Self::Voxtral { first } => {
                // This decoder switches on an absolute frame boundary, not
                // on the amount left after the initial small chunks.
                let width = if window.total() <= steady {
                    *first
                } else {
                    steady
                };
                if window.total().is_multiple_of(width) {
                    1
                } else {
                    usize::MAX
                }
            }
            Self::Audio8 { initial: default } => {
                let first = initial(request, *default, steady)?;
                if first != 0 && window.total() <= steady {
                    first
                } else {
                    steady
                }
            }
            Self::FishSpeech {
                initial: default,
                single,
                ..
            } => {
                let first = initial(request, *default, steady)?;
                let coverage = if *single {
                    first
                } else {
                    steady.checked_div(first).unwrap_or(0) * first
                };
                if window.sent < coverage {
                    first
                } else {
                    busy
                }
            }
        };
        Ok(width)
    }
}

impl StagePolicy for Codec {
    fn build<'py>(&mut self, step: Step<'_, 'py>) -> PyResult<Payload<'py>> {
        let py = step.output.py();
        let torch = Torch(self.torch.bind(py));
        let id = step
            .request
            .getattr("external_req_id")?
            .extract::<String>()?;
        if matches!(self.family, Family::Breeze { .. }) && id.ends_with("__cfg_uncond") {
            return Ok(None);
        }
        let finished = step.finished
            || (step.request.hasattr("is_finished")?
                && step.request.call_method0("is_finished")?.is_truthy()?);
        if step.output.is_none() && !finished {
            return Ok(None);
        }
        let window = self.windows.entry(id.clone()).or_default();
        if window.closed {
            return Ok(None);
        }
        let before = window.pending();
        self.family.append(torch, window, step.output)?;
        let pending = window.pending();
        if !finished
            && (pending == 0
                || (pending == before
                    && matches!(self.family, Family::Audio8 { .. } | Family::Voxtral { .. })))
        {
            return Ok(None);
        }
        let busy = match &self.family {
            Family::FishSpeech {
                backlog: Some(schedule),
                ..
            } => schedule.target(&self.windows, self.steady),
            _ => self.steady,
        };
        let window = self.windows.get_mut(&id).expect("active window");
        let target = match self.family.target(step.request, window, self.steady, busy) {
            Ok(width) => width,
            Err(error) => {
                // A bad request override invalidates the entire window,
                // including the frame just added for the backlog decision.
                self.windows.remove(&id);
                return Err(error);
            }
        };
        if pending < target && !finished {
            return Ok(None);
        }
        // Fish Omni consumes at most one ramp slot per callback. The other
        // families ship the entire suffix when that callback fills a slot.
        let count = if !finished && matches!(self.family, Family::FishOmni { .. }) {
            target
        } else {
            pending
        };
        let info = meta(torch, finished)?;
        let mut left = self.left.min(window.sent);
        let mut retain = self.left;
        if matches!(self.family, Family::Audio8 { .. }) && window.total() <= self.steady {
            // The small first chunks include the entire prefix. Keep it
            // until ordinary fixed-overlap generation has begun.
            retain = self.steady.max(retain);
            if count < self.steady {
                left = window.sent;
            }
        }
        let audio = match &self.family {
            Family::Liquid => {
                info.set_item("stream_finished", torch.flag(finished)?)?;
                info.set_item("req_id", [&id])?;
                if count == 0 {
                    empty_matrix(torch, 12)?
                } else {
                    window.stack(torch, 0, count, false)?
                }
            }
            Family::Breeze { .. } => {
                info.set_item("request_id", &id)?;
                info.set_item("left_context_size", 0)?;
                if count == 0 {
                    long_tensor(torch, "empty", 0)?
                } else {
                    window
                        .stack(torch, 0, count, false)?
                        .call_method0("flatten")?
                }
            }
            Family::FishOmni { .. } if count == 0 => empty_matrix(torch, 10)?,
            _ if count == 0 => long_tensor(torch, "empty", 0)?,
            Family::Voxtral { .. } => {
                let header = torch.0.call_method1("tensor", ([left, count],))?;
                let body = window
                    .stack(torch, left, count, true)?
                    .call_method0("flatten")?;
                torch.cat(&header, &body)?
            }
            family => {
                info.set_item("left_context_size", left)?;
                if matches!(family, Family::FishOmni { .. }) {
                    info.set_item("chunk_seq", window.sequence)?;
                }
                let matrix = window.stack(torch, left, count, false)?;
                if matches!(family, Family::FishSpeech { matrix: false, .. }) {
                    matrix.call_method0("flatten")?
                } else {
                    matrix
                }
            }
        };
        let payload = packet(audio, &info)?;
        window.advance(count, retain, finished);
        Ok(Some(payload))
    }

    fn reset_segment(&mut self, stream: &str) {
        self.clear(stream);
    }

    fn clear(&mut self, stream: &str) {
        self.windows.remove(stream);
    }
}
