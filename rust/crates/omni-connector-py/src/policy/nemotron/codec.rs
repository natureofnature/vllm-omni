// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use super::*;

const PROMPT: &str = "nvc_logical_prompt_len";
const FLAT: &str = "meta.nvc_logical_prompt_len";

struct Cursor {
    prompt: i64,
    sent: usize,
    // Some means the codec keeps causal state. A held suffix counts as
    // observed even before the next batch is large enough to publish.
    seen: Option<usize>,
    pending: Option<Py<PyAny>>,
}

pub(super) struct Wave {
    torch: Py<PyModule>,
    cadence: Option<usize>,
    sessions: HashMap<String, Cursor>,
}

impl Wave {
    pub(super) fn new(torch: Py<PyModule>, cadence: Option<usize>) -> Self {
        Self {
            torch,
            cadence,
            sessions: HashMap::new(),
        }
    }
}

fn scalar(torch: Torch<'_, '_>, flag: &Bound<'_, PyAny>) -> PyResult<bool> {
    if torch.is_tensor(flag)? {
        match numel(flag)? {
            0 => return Ok(false),
            1 => {}
            _ => {
                return Err(PyValueError::new_err(format!(
                    "Expected scalar boolean metadata, got tensor shape {}.",
                    flag.getattr("shape")?.str()?
                )))
            }
        }
    }
    if flag.hasattr("item")? {
        flag.call_method0("item")?.is_truthy()
    } else {
        flag.is_truthy()
    }
}

fn audio<'py>(source: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    if source.is_instance_of::<PyDict>() {
        let nested = get(&get(source, "codes")?, "audio")?;
        return if nested.is_none() {
            get(source, "codes.audio")
        } else {
            Ok(nested)
        };
    }
    Ok(source.py().None().into_bound(source.py()))
}

fn prompt(source: &Bound<'_, PyAny>) -> PyResult<Option<i64>> {
    for key in [PROMPT, FLAT] {
        let length = info_get(source, key)?;
        if !length.is_none() {
            return int(&length).map(Some);
        }
    }
    Ok(None)
}

fn trim<'py>(codes: &Bound<'py, PyAny>, prompt: i64) -> PyResult<Bound<'py, PyAny>> {
    let codes = if codes.getattr("ndim")?.eq(1)? {
        codes.call_method1("reshape", (1, -1))?
    } else {
        codes.clone()
    };
    slice(&codes, prompt.saturating_sub(1).max(0) as isize, isize::MAX)
}

fn long_cpu<'py>(torch: Torch<'_, 'py>, codes: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    codes
        .call_method0("detach")?
        .call_method1("to", ("cpu", torch.0.getattr("long")?))
}

// No audio on a causal wake means keep polling. The lifetime of this codec
// belongs to the session, including across scheduler segment boundaries.
fn chunk<'py>(
    torch: Torch<'_, 'py>,
    session: Option<&str>,
    finished: bool,
    data: Option<(Bound<'py, PyAny>, usize)>,
) -> PyResult<Payload<'py>> {
    let meta = PyDict::new(torch.0.py());
    meta.set_item("finished", torch.flag(finished)?)?;
    meta.set_item("codec_streaming", session.is_some())?;
    if let Some(id) = session {
        meta.set_item("request_id", id)?;
        meta.set_item("is_segment_finished", torch.flag(false)?)?;
    }
    let codes = if let Some((codes, context)) = data {
        meta.set_item("left_context_size", context)?;
        codes
    } else {
        long_tensor(torch, "empty", 0)?
    };
    packet(codes, &meta).map(Some)
}

fn full<'py>(step: &Step<'_, 'py>, torch: Torch<'_, 'py>) -> PyResult<Payload<'py>> {
    let py = step.output.py();
    let sources = [
        attr(step.request, "additional_information")?,
        attr(step.request, "additional_information_cpu")?,
        attr(step.request, "model_intermediate_buffer")?,
    ];
    let mut codes = py.None().into_bound(py);
    for source in [&sources[0], &sources[1], step.output] {
        codes = audio(source)?;
        if !codes.is_none() {
            break;
        }
    }
    if !torch.is_tensor(&codes)? || numel(&codes)? == 0 {
        py.import("logging")?
            .call_method1("getLogger", ("vllm_omni.rust_full.nemotron_voicechat",))?
            .call_method1(
                "error",
                ("nemotron_voicechat talker full-payload producer found no codes",),
            )?;
        return chunk(torch, None, true, None);
    }
    for source in sources.iter().chain([step.output]) {
        if let Some(length) = prompt(source)? {
            let trimmed = trim(&codes, length)?;
            if rows(&trimmed)? == 0 {
                return chunk(torch, None, true, None);
            }
            let meta = PyDict::new(py);
            meta.set_item("finished", torch.flag(true)?)?;
            return packet(long_cpu(torch, &trimmed)?, &meta).map(Some);
        }
    }
    Err(PyValueError::new_err(
        "NemotronVoiceChat talker request is missing 'nvc_logical_prompt_len' for code2wav",
    ))
}

fn stream_prompt(
    output: &Bound<'_, PyAny>,
    info: &Bound<'_, PyAny>,
    old: Option<&Cursor>,
) -> PyResult<i64> {
    if let Some(length) = prompt(output)? {
        return Ok(length);
    }
    for key in [PROMPT, "num_processed_tokens"] {
        let length = info_get(info, key)?;
        if !length.is_none() {
            return int(&length);
        }
    }
    old.map(|s| s.prompt).ok_or_else(|| PyValueError::new_err(
        "NemotronVoiceChat talker request is missing its logical prompt length ('nvc_logical_prompt_len' or async meta.num_processed_tokens)",
    ))
}

impl StagePolicy for Wave {
    fn replace_keys(&self) -> &'static [&'static str] {
        if self.cadence.is_none() {
            &["codes", "codes.audio", "meta", FLAT]
        } else {
            &[]
        }
    }

    fn clear(&mut self, stream: &str) {
        self.sessions.remove(stream);
    }

    fn build<'py>(&mut self, step: Step<'_, 'py>) -> PyResult<Payload<'py>> {
        let py = step.output.py();
        let torch = Torch(self.torch.bind(py));
        let Some(cadence) = self.cadence else {
            return full(&step, torch);
        };
        let stream = step
            .request
            .getattr("external_req_id")?
            .extract::<String>()?;
        let info = request_info(step.request)?;
        let old = self.sessions.get(&stream);
        let causal = scalar(torch, &info_get(&info, "codec_streaming")?)?
            || scalar(torch, &info_get(step.output, "codec_streaming")?)?
            || old.is_some_and(|s| s.seen.is_some());
        let finished = step.finished && !causal;
        let session = causal.then_some(stream.as_str());
        let mut codes = audio(step.output)?;
        let length = if torch.is_tensor(&codes)? && numel(&codes)? > 0 {
            stream_prompt(step.output, &info, old)?
        } else if !finished {
            return if causal {
                chunk(torch, session, false, None)
            } else {
                Ok(None)
            };
        } else if let Some((pending, length)) =
            old.and_then(|s| s.pending.as_ref().map(|p| (p, s.prompt)))
        {
            // The scheduler can issue EOF as a separate operation. Use the
            // prompt associated with the held prefix, never a later override.
            codes = pending.bind(py).clone();
            length
        } else {
            return chunk(torch, None, true, None);
        };
        let trimmed = trim(&codes, length)?;
        let count = rows(&trimmed)?;
        let sent = old.map_or(0, |s| s.sent);
        let mut next = Cursor {
            prompt: length,
            sent,
            seen: causal.then_some(count),
            pending: None,
        };
        let result = if causal {
            let seen = old.and_then(|s| s.seen).unwrap_or_default();
            if count < seen {
                return Err(PyValueError::new_err(format!(
                    "NemotronVoiceChat duplex talker code history shrank from {seen} to {count} frames"
                )));
            }
            let mut suffix = long_cpu(torch, &slice(&trimmed, seen as isize, isize::MAX)?)?;
            if let Some(pending) = old.and_then(|s| s.pending.as_ref()) {
                let width = trimmed.getattr("shape")?.get_item(-1)?;
                suffix = torch.cat(
                    &pending.bind(py).call_method1("reshape", (-1, width))?,
                    &suffix,
                )?;
            }
            let new_rows = rows(&suffix)?;
            if new_rows < cadence {
                if new_rows > 0 {
                    // Avoid pinning an entire cumulative prefix for a few rows.
                    next.pending = Some(suffix.call_method0("clone")?.unbind());
                }
                chunk(torch, session, false, None)?
            } else {
                next.sent += new_rows;
                chunk(torch, session, false, Some((suffix, 0)))?
            }
        } else if count <= sent && !finished {
            return Ok(None);
        } else if !finished && count - sent < cadence {
            next.pending = Some(codes.call_method0("detach")?.unbind());
            None
        } else if count <= sent && sent > 0 {
            return chunk(torch, None, true, None);
        } else {
            next.sent = count;
            chunk(
                torch,
                None,
                finished,
                Some((long_cpu(torch, &trimmed)?, sent)),
            )?
        };
        self.sessions.insert(stream, next);
        Ok(result)
    }
}
