// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Each bridge owns its own tool cache. Checkpoint paths identify immutable
//! model revisions over its lifetime. A new path or processor starts cold.

use super::*;
use pyo3::exceptions::PyRuntimeError;
use std::collections::HashMap;
use std::sync::Mutex;

pub(super) struct Tools {
    pub tokenizer: Py<PyAny>,
    pub languages: Option<Py<PyDict>>,
    pub dialects: Option<Py<PyDict>>,
}

impl Tools {
    fn new(tokenizer: Bound<'_, PyAny>) -> Self {
        Self {
            tokenizer: tokenizer.unbind(),
            languages: None,
            dialects: None,
        }
    }

    fn configured(
        tokenizer: Bound<'_, PyAny>,
        cfg: &Bound<'_, PyAny>,
        from_file: bool,
    ) -> PyResult<Self> {
        let py = tokenizer.py();
        let mapping = py.import("collections.abc")?.getattr("Mapping")?;
        let table = |key| -> PyResult<Option<Py<PyDict>>> {
            let val = if from_file {
                get(cfg, key)?
            } else {
                attr(cfg, key)?
            };
            if val.is_instance(&mapping)? {
                Ok(Some(
                    py.import("builtins")?
                        .call_method1("dict", (val,))?
                        .cast_into::<PyDict>()?
                        .unbind(),
                ))
            } else {
                Ok(None)
            }
        };
        Ok(Self {
            tokenizer: tokenizer.unbind(),
            languages: table("codec_language_id")?,
            dialects: table("spk_is_dialect")?,
        })
    }
}

impl Backend {
    fn name(self) -> &'static str {
        match self {
            Self::S2 => "s2_pro",
            Self::Drama => "drama3",
            Self::Qwen => "qwen3_tts",
        }
    }

    fn trust(self) -> bool {
        self != Self::Drama
    }

    fn model_path(self, info: &Bound<'_, PyDict>) -> PyResult<String> {
        let last = match self {
            Self::S2 => "fish_s2_pro_model",
            Self::Drama => "drama3_model",
            Self::Qwen => "qwen3_tts_model",
        };
        for key in ["tts_tokenizer", "tts_model", last] {
            let mut value = get(info, key)?;
            if let Ok(values) = value.cast::<PyList>() {
                if !values.is_empty() {
                    value = values.get_item(0)?;
                }
            }
            if let Ok(path) = value.cast::<PyString>() {
                let text = router::strip(path.to_str()?);
                if !text.is_empty() {
                    return Ok(text.to_owned());
                }
            }
        }
        // The model plugin owns this path and can change it between
        // utterances. Do not borrow any of the reference bridge's tools.
        let defaults = info
            .py()
            .import("vllm_omni.model_executor.stage_input_processors.fish_realtime")?
            .getattr("_default_tts_model_paths")?;
        if let Some(path) = get(&defaults, self.name())?.extract::<Option<String>>()? {
            if !path.is_empty() {
                return Ok(path);
            }
        }
        let processor = match self {
            Self::S2 => "thinker2s2pro requires a real s2_pro tokenizer/config",
            Self::Drama => "thinker2drama3 requires a real drama3 tokenizer/config",
            Self::Qwen => "thinker2qwen3tts requires a real Qwen3-TTS tokenizer/config",
        };
        Err(PyRuntimeError::new_err(format!("{processor} to compute exact prompt_token_ids length (pass '_tts_tokenizer' or 'tts_model' in additional_information, or configure the TTS stage model path).")))
    }

    fn load(self, py: Python<'_>, path: &str) -> PyResult<Tools> {
        let lib = py.import("transformers")?;
        let opts = PyDict::new(py);
        opts.set_item("trust_remote_code", self.trust())?;
        if self == Self::Qwen {
            opts.set_item("padding_side", "left")?;
        }
        let tokenizer =
            lib.getattr("AutoTokenizer")?
                .call_method("from_pretrained", (path,), Some(&opts))?;
        if self != Self::Qwen {
            return Ok(Tools::new(tokenizer));
        }
        let config = py
            .import("pathlib")?
            .call_method1("Path", (path, "config.json"))?;
        if config.call_method0("is_file")?.is_truthy()? {
            let contents = config.call_method1("read_text", ("utf-8",))?;
            let raw = py.import("json")?.call_method1("loads", (contents,))?;
            if !raw.is_instance_of::<PyDict>() {
                return Ok(Tools::new(tokenizer));
            }
            let talker = get(&raw, "talker_config")?;
            return Tools::configured(
                tokenizer,
                if talker.is_instance_of::<PyDict>() {
                    &talker
                } else {
                    &raw
                },
                true,
            );
        }
        opts.del_item("padding_side")?;
        let hf = lib
            .getattr("AutoConfig")?
            .call_method("from_pretrained", (path,), Some(&opts))?;
        let talker = attr(&hf, "talker_config")?;
        Tools::configured(
            tokenizer,
            if talker.is_truthy()? { &talker } else { &hf },
            false,
        )
    }
}

#[derive(Default)]
pub(super) struct Cache(Mutex<HashMap<(String, bool), Arc<Tools>>>);

impl Cache {
    pub fn tools(&self, backend: Backend, info: &Bound<'_, PyDict>) -> PyResult<Arc<Tools>> {
        let injected = get(info, "_tts_tokenizer")?;
        if !injected.is_none() {
            let tools = if backend == Backend::Qwen {
                Tools::configured(injected, &get(info, "_tts_talker_config")?, false)?
            } else {
                Tools::new(injected)
            };
            return Ok(Arc::new(tools));
        }
        let key = (backend.model_path(info)?, backend.trust());
        if let Some(tools) = self
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
            .cloned()
        {
            return Ok(tools);
        }
        // Import, construction and the discard of a concurrent loader's
        // duplicate all run outside the lock. Only complete entries publish.
        let tools = Arc::new(backend.load(info.py(), &key.0)?);
        let winner = {
            let mut cache = self.0.lock().unwrap_or_else(|e| e.into_inner());
            Arc::clone(cache.entry(key).or_insert_with(|| Arc::clone(&tools)))
        };
        Ok(winner)
    }
}
