// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use super::*;

const COVO_AUDIO_TOKEN_INDEX: i64 = 151671;

#[derive(Clone, Copy)]
enum Full {
    Liquid,
    Covo,
}

struct Utterance(Full, Py<PyModule>);

pub(in crate::policy) fn liquid_full(
    _: &str,
    config: Config<'_, '_>,
) -> PyResult<Box<dyn StagePolicy>> {
    Ok(Box::new(Utterance(
        Full::Liquid,
        config.extra.py().import("torch")?.unbind(),
    )))
}

pub(in crate::policy) fn covo_full(
    _: &str,
    config: Config<'_, '_>,
) -> PyResult<Box<dyn StagePolicy>> {
    Ok(Box::new(Utterance(
        Full::Covo,
        config.extra.py().import("torch")?.unbind(),
    )))
}

pub(in crate::policy) fn liquid_input() -> Box<dyn InputTransform> {
    Box::new(Full::Liquid)
}

pub(in crate::policy) fn covo_input() -> Box<dyn InputTransform> {
    Box::new(Full::Covo)
}

fn covo_codes(ids: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
    let mut codes = Vec::new();
    for value in ids.try_iter()? {
        let token = value?.extract::<i64>()?;
        if token >= COVO_AUDIO_TOKEN_INDEX {
            codes.push(token - COVO_AUDIO_TOKEN_INDEX);
        }
    }
    if codes.is_empty() {
        codes.push(-1);
    }
    Ok(codes)
}

impl StagePolicy for Utterance {
    fn build<'py>(&mut self, step: Step<'_, 'py>) -> PyResult<Payload<'py>> {
        let py = step.output.py();
        let torch = Torch(self.1.bind(py));
        match self.0 {
            Full::Liquid => {
                let audio = match frames::liquid(torch, step.output)? {
                    Some(rows) => rows
                        .call_method1("transpose", (0, 1))?
                        .call_method0("contiguous")?,
                    None => empty_matrix(torch, 12)?,
                };
                let info = PyDict::new(py);
                info.set_item("finished", true)?;
                Ok(Some(packet(audio, &info)?))
            }
            Full::Covo => {
                let ids = attr(step.request, "output_token_ids")?;
                if ids.is_none() || ids.is_empty()? {
                    // The producer warns, records a withheld payload and
                    // still settles the consumer's wait with a terminal.
                    return Ok(None);
                }
                let audio = PyList::new(py, covo_codes(&ids)?)?.into_any();
                Ok(Some(packet(audio, &meta(torch, true)?)?))
            }
        }
    }
}

impl InputTransform for Full {
    fn transform<'py>(
        &mut self,
        sources: &Bound<'py, PyAny>,
        _prompt: Option<&Bound<'py, PyAny>>,
        _streaming: bool,
        _new_prompt_len: Option<usize>,
    ) -> PyResult<Bound<'py, PyList>> {
        let py = sources.py();
        let output = PyList::empty(py);
        for source in sources.try_iter()? {
            let source = source?;
            let item = PyDict::new(py);
            let length = match self {
                Full::Liquid => 1,
                Full::Covo => {
                    let ids = source
                        .getattr("outputs")?
                        .get_item(0)?
                        .getattr("token_ids")?;
                    for key in [
                        "additional_information",
                        "multi_modal_data",
                        "mm_processor_kwargs",
                    ] {
                        item.set_item(key, py.None())?;
                    }
                    covo_codes(&ids)?.len()
                }
            };
            item.set_item(
                "prompt_token_ids",
                PyList::new(py, [0])?.call_method1("__mul__", (length,))?,
            )?;
            output.append(item)?;
        }
        Ok(output)
    }
}
