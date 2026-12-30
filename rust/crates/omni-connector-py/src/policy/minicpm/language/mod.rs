// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! MiniCPM-o 4.5 and 5.5 language → Talker engine handoff. The speaker
//! conditions are produced locally; no transport credit is consumed.

mod decoder;
mod duplex;
mod ledger;
mod live;
mod output;
mod state;
mod tokens;
mod voice;

use super::*;
use crate::policy::bridge::context::{Call, EngineProcessor};
use duplex::{Speech, Unit};
use ledger::Ledger;
use output::prompt;
use pyo3::exceptions::PyRuntimeError;
pub(in crate::policy) use state::Receipt;
use state::Transaction;
use tokens::Special;
use voice::Prompt;

const UNIT_BUDGET: usize = 26;

pub(in crate::policy) fn check_decoder(py: Python<'_>) -> PyResult<()> {
    let decoder = py.import("tokenizers.decoders")?.getattr("DecodeStream")?;
    if !attr(&decoder, "__copy__")?.is_callable() {
        return Err(PyRuntimeError::new_err(
            "MiniCPM-o 5.5 requires independent DecodeStream copies",
        ));
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq)]
enum Language {
    Mini45,
    Mini55,
}

pub(in crate::policy) fn four() -> Box<dyn InputTransform> {
    Box::new(Language::Mini45)
}
pub(in crate::policy) fn five() -> Box<dyn InputTransform> {
    Box::new(Language::Mini55)
}

fn multimodal<'py>(
    source: &Bound<'py, PyAny>,
    out: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    for row in [source, out] {
        let data = attr(row, "multimodal_output")?;
        if delta::mapping(&data)? {
            return Ok(data);
        }
    }
    Ok(PyDict::new(source.py()).into_any())
}

fn text(output: &Bound<'_, PyAny>, native: bool) -> PyResult<String> {
    if !native {
        if let Ok(all) = attr(output, "cumulative_text")?.cast::<PyString>() {
            return Ok(all.to_str()?.to_owned());
        }
    }
    Ok(attr(output, "text")?
        .extract::<Option<String>>()?
        .unwrap_or_default())
}

impl Language {
    fn row<'py>(
        self,
        tx: &mut Transaction<'py>,
        torch: Torch<'_, 'py>,
        index: usize,
        prompt_info: Option<&Prompt<'py>>,
        multimodal_data: bool,
    ) -> PyResult<Payload<'py>> {
        let aligned = self == Self::Mini55;
        let (source, request) = tx.request(index);
        let id = request.to_owned();
        let py = source.py();
        let output = source.getattr("outputs")?.get_item(0)?;
        let mm = multimodal(source, &output)?;
        if let Some(marker) = prompt_info.and_then(|p| p.marker.as_ref()) {
            return live::unit(torch, marker, &mm, &output);
        }
        let special = Special::read(&mm)?;
        let (native, before) = tokens::prompt(&mm, source)?;
        let ids = tokens::output(&output, false)?;
        let initial = text(&output, native)?;
        let mut unit = if native {
            duplex::prepare(tx, index, ids, initial, &special, aligned)?
        } else {
            Unit {
                ids,
                text: initial,
                start: false,
            }
        };
        let Some(ledger) = Ledger::read(&mm, &output)? else {
            if native && special.controls(&unit.ids) {
                return Ok(None);
            }
            return Err(PyValueError::new_err(
                "No latent or hidden_states found in thinker output",
            ));
        };

        let speech = if native {
            let Some((mut speech, decision)) =
                Speech::select(torch, &mut unit, &before, &mm, &ledger, &special, aligned)?
            else {
                // Voice validation is part of the handoff, even for a
                // decision without a condition.
                if prompt_info.is_none_or(|p| p.reference.is_none()) {
                    voice::runtime(torch, tx.duplex())?;
                }
                return Ok(None);
            };
            speech.finalize(tx, &mut unit, &special, decision, aligned)?;
            Some(speech)
        } else {
            None
        };
        let buffer = output::buffer(py, &id, &before, &unit.ids, &unit.text)?;
        if let Some((wave, rate)) = prompt_info.and_then(|p| p.reference.as_ref()) {
            voice::attach(&buffer, wave, *rate)?;
        } else if native {
            if let Some((wave, rate)) = voice::runtime(torch, tx.duplex())? {
                voice::attach(&buffer, &wave, rate)?;
            }
        }
        let ids = match speech {
            Some(speech) => output::duplex(tx, &buffer, &unit, &speech, &special, aligned)?,
            None => output::turn(
                torch, &buffer, &before, &unit.ids, &special, &ledger, aligned,
            )?,
        };
        let media = prompt_info.filter(|_| multimodal_data).map(|p| &p.media);
        prompt(&buffer, &ids, media).map(Some)
    }
}

impl EngineProcessor for Language {
    fn call<'py>(&self, input: Call<'_, 'py>) -> PyResult<Bound<'py, PyList>> {
        let count = input.sources.len()?;
        if count == 0 {
            return Err(PyValueError::new_err("source_outputs cannot be empty"));
        }
        let py = input.sources.py();
        let library = py.import("torch")?;
        let torch = Torch(&library);
        let mut tx = Transaction::new(input)?;
        let mut prompts = HashMap::new();
        if let Some(prompt) = input.prompt {
            if let Ok(list) = prompt.cast::<PyList>() {
                for (i, item) in list.iter().take(count).enumerate() {
                    prompts.insert(tx.request(i).1.to_owned(), Prompt::parse(torch, &item)?);
                }
            } else {
                prompts.insert(tx.request(0).1.to_owned(), Prompt::parse(torch, prompt)?);
            }
        }
        let result = PyList::empty(py);
        for i in 0..count {
            let info = prompts.get(tx.request(i).1);
            if let Some(row) = self.row(&mut tx, torch, i, info, input.multimodal)? {
                result.append(row)?
            }
        }
        tx.finish(input)?;
        Ok(result)
    }
}
