// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Optional ASR → response judge → AURA bridge. Turns live only in the
//! orchestrator request. Never stage a new turn before its prompt succeeds.

mod prompt;
mod verdict;

use super::*;

const JUDGE: &str = "vllm_omni.engine.duplex.response_judge";
const KEY: &str = "response_judge";

pub(in crate::policy) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(verdict::aura_judge_counts, module)?)?;
    module.add_function(wrap_pyfunction!(verdict::aura_judge_verdict, module)?)?;
    Ok(())
}

#[derive(Clone)]
struct Before;
#[derive(Clone)]
struct After;

pub(in crate::policy) fn before() -> Box<dyn InputTransform> {
    Box::new(Before)
}
pub(in crate::policy) fn after() -> Box<dyn InputTransform> {
    Box::new(After)
}

struct Turns<'py> {
    bridge: Bound<'py, PyDict>,
    active: Option<Bound<'py, PyDict>>,
    saved: HashMap<String, Option<Bound<'py, PyAny>>>,
}

impl<'py> Turns<'py> {
    fn read(input: Call<'_, 'py>, guard: &Guard<'py>) -> PyResult<Self> {
        let missing = || {
            PyRuntimeError::new_err("response judge requires request-owned streaming bridge state")
        };
        let context = input.context.ok_or_else(missing)?;
        let bridge = attr(context, "bridge_states")?
            .cast_into::<PyDict>()
            .map_err(|_| missing())?;
        let active = bridge
            .get_item(KEY)?
            .map(|d| d.cast_into::<PyDict>())
            .transpose()?;
        let mut saved = HashMap::new();
        for (_, id) in &guard.rows {
            let old = active
                .as_ref()
                .map(|d| d.get_item(id))
                .transpose()?
                .flatten();
            saved.insert(id.clone(), old);
        }
        Ok(Self {
            bridge,
            active,
            saved,
        })
    }

    fn check(&self) -> PyResult<()> {
        let stale = || PyRuntimeError::new_err("stale response judge handoff after a turn change");
        match (self.bridge.get_item(KEY)?, &self.active) {
            (None, None) => return Ok(()),
            (Some(current), Some(previous)) if current.is(previous) => {}
            _ => return Err(stale()),
        }
        if let Some(active) = &self.active {
            for (id, old) in &self.saved {
                match (active.get_item(id)?, old) {
                    (None, None) => {}
                    (Some(current), Some(previous)) if current.is(previous) => {}
                    _ => return Err(stale()),
                }
            }
        }
        Ok(())
    }

    fn publish(&self, staged: &Bound<'py, PyDict>) -> PyResult<()> {
        self.check()?;
        if staged.is_empty() {
            return Ok(());
        }
        match &self.active {
            Some(existing) => existing.update(staged.as_mapping()),
            None => self.bridge.set_item(KEY, staged),
        }
    }
}

// Both sides of the judge broadcast the same singleton prompt. Multiple
// prompts are paired before filtering, in the original request order.
fn prompts<'py>(input: Call<'_, 'py>, guard: &Guard<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let py = input.sources.py();
    let items = match input.prompt {
        Some(item) => item
            .cast::<PyList>()
            .cloned()
            .or_else(|_| PyList::new(py, [item]))?,
        None => PyList::empty(py),
    };
    let mapping = py.import("collections.abc")?.getattr("Mapping")?;
    let mut indexed = HashMap::new();
    for (index, (_, id)) in guard.rows.iter().enumerate() {
        let i = if items.len() == 1 { 0 } else { index };
        let item = if i < items.len() {
            items.get_item(i)?
        } else {
            py.None().into_bound(py)
        };
        let row = if let Ok(dict) = item.cast::<PyDict>() {
            dict.clone()
        } else if item.is_instance(&mapping)? {
            py.import("builtins")?
                .call_method1("dict", (item,))?
                .cast_into::<PyDict>()?
        } else {
            PyDict::new(py)
        };
        indexed.insert(id, row);
    }
    guard
        .rows
        .iter()
        .map(|(_, id)| {
            indexed
                .get(id)
                .cloned()
                .ok_or_else(|| PyRuntimeError::new_err("missing response judge input"))
        })
        .collect()
}

impl EngineProcessor for Before {
    fn call<'py>(&self, input: Call<'_, 'py>) -> PyResult<Bound<'py, PyList>> {
        let py = input.sources.py();
        let guard = Guard::capture(input)?;
        let turns = Turns::read(input, &guard)?;
        let context = input
            .context
            .ok_or_else(|| PyRuntimeError::new_err("missing response judge context"))?;
        let decoder = attr(context, "source_token_decoder")?;
        let config = input
            .target
            .ok_or_else(|| PyValueError::new_err("response judge requires target_model_config"))?;
        let rows = prompts(input, &guard)?;
        let stamps = Owners::capture(&guard, &rows)?;
        guard.check()?;
        let api = py.import(JUDGE)?;
        let spec = api
            .getattr("JudgeSpec")?
            .call_method1("for_model_config", (config,))?;
        let ctor = api.getattr("_PendingTurn")?;
        let kwargs = PyDict::new(py);
        kwargs.set_item(
            "evaluate",
            py.import("_omni_shm")?.getattr("aura_judge_verdict")?,
        )?;
        let staged = PyDict::new(py);
        let result = PyList::empty(py);
        for ((source, key), row) in guard.rows.iter().zip(rows) {
            let transcript = text::transcript(source, &additional(&row)?)?;
            let prompt = prompt::build(&spec, &transcript, config)?;
            let turn = ctor.call((&spec, transcript, source, &decoder), Some(&kwargs))?;
            staged.set_item(key, turn)?;
            result.append(prompt)?;
        }
        stamps.check_prompts(&prompts(input, &guard)?)?;
        if !decoder.is(attr(context, "source_token_decoder")?) {
            return Err(PyRuntimeError::new_err("stale response judge decoder"));
        }
        guard.check()?;
        turns.publish(&staged)?;
        Ok(result)
    }
}

impl EngineProcessor for After {
    fn call<'py>(&self, input: Call<'_, 'py>) -> PyResult<Bound<'py, PyList>> {
        let py = input.sources.py();
        let guard = Guard::capture(input)?;
        let turns = Turns::read(input, &guard)?;
        // Pair before applying verdicts. Dropping a rejected leading row
        // must not give its video or session metadata to the next one.
        let mapped = prompts(input, &guard)?;
        let stamps = Owners::capture(&guard, &mapped)?;
        let callback = py.import("_omni_shm")?.getattr("aura_judge_verdict")?;
        let verdict = py.import(JUDGE)?.getattr("_cached_rejects")?;
        let mut rows = Vec::new();
        for ((output, key), prompt) in guard.rows.iter().zip(mapped) {
            let pending = turns
                .saved
                .get(key)
                .and_then(Option::as_ref)
                .ok_or_else(|| {
                    PyRuntimeError::new_err("response judge has no ASR output for request")
                })?;
            if !attr(pending, "evaluate")?.is(&callback) {
                return Err(PyRuntimeError::new_err(
                    "rust_full requires the native response judge evaluator",
                ));
            }
            // Only the normalized text used by the judge may reach AURA.
            // A later poll can reuse and mutate the ASR completion object.
            let text = asr::Transcript::Judged(pending.getattr("transcript")?.extract()?);
            if !verdict.call1((pending, output))?.is_truthy()? {
                // AURA consumes the recorded ASR text directly. Keep
                // source_token_decoder intact on both success and error.
                rows.push(asr::Row::new(text, prompt)?);
            }
        }
        asr::prepare(&rows, input, &guard, || {
            stamps.check_prompts(&prompts(input, &guard)?)?;
            turns.check()
        })
    }
}
