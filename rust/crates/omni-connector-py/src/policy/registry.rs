// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Explicit compiled hooks and their endpoint contracts. Only the scheduler
//! knows the resolved pipeline, so it verifies the complete directed graph
//! before admission. Each worker also validates its local role independently.

use super::*;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

type Role = (&'static str, &'static str);
type Factory = fn(&str, Config<'_, '_>) -> PyResult<Box<dyn StagePolicy>>;

pub(super) struct Input {
    pub(super) path: &'static str,
    pub(super) construct: fn() -> Box<dyn InputTransform>,
    calls: AtomicU64,
}

impl Input {
    pub(super) fn count(&self) {
        self.calls.fetch_add(1, Relaxed);
    }
}

#[pyfunction]
pub(super) fn input_policy_counts() -> HashMap<&'static str, u64> {
    EDGES
        .iter()
        .filter_map(|edge| edge.input)
        .map(|input| (input.path, input.calls.load(Relaxed)))
        .collect()
}

pub(super) struct Edge {
    pub(super) path: &'static str,
    pub(super) construct: Factory,
    streaming: bool,
    from: Role,
    to: Role,
    input: Option<&'static Input>,
    can_start: bool,
    can_end: bool,
}

const THINKER: Role = ("thinker", "ar");
const TALKER: Role = ("talker", "ar");
const CODE2WAV: Role = ("code2wav", "generation");
static OMNI_INPUT: Input = Input {
    path: "vllm_omni.model_executor.stage_input_processors.qwen3_omni.thinker2talker_token_only",
    construct: omni::input,
    calls: AtomicU64::new(0),
};

const TTS: Role = ("qwen3_tts", "ar");
static TTS_INPUT: Input = Input {
    path: "vllm_omni.model_executor.stage_input_processors.qwen3_tts.talker2code2wav_token_only",
    construct: tts::input,
    calls: AtomicU64::new(0),
};

// A codec link joins one AR source and its generation decoder. Its
// synchronous form can also own the corresponding token-only input hook.
const fn codec(
    path: &'static str,
    construct: Factory,
    source: &'static str,
    target: &'static str,
    input: Option<&'static Input>,
) -> Edge {
    Edge {
        path,
        construct,
        streaming: input.is_none(),
        from: (source, "ar"),
        to: (target, "generation"),
        input,
        can_start: true,
        can_end: true,
    }
}

static LIQUID_INPUT: Input = Input {
    path: "vllm_omni.model_executor.stage_input_processors.lfm3_omni.temporal_to_codec_token_only",
    construct: audio::liquid_input,
    calls: AtomicU64::new(0),
};

static COVO_INPUT: Input = Input {
    path: "vllm_omni.model_executor.stage_input_processors.covo_audio.llm2code2wav_token_only",
    construct: audio::covo_input,
    calls: AtomicU64::new(0),
};

static AUDEX_INPUT: Input = Input {
    path: "vllm_omni.model_executor.stage_input_processors.audex.thinker2code2wav_token_only",
    construct: audio::audex_input,
    calls: AtomicU64::new(0),
};

static MIMO_INPUT: Input = Input {
    path: "vllm_omni.model_executor.stage_input_processors.mimo_audio.llm2code2wav_token_only",
    construct: audio::mimo_input,
    calls: AtomicU64::new(0),
};

static PERSONA_INPUT: Input = Input {
    path: "vllm_omni.model_executor.stage_input_processors.personaplex.talker2code2wav_token_only",
    construct: audio::persona_input,
    calls: AtomicU64::new(0),
};

static HIGGS_INPUT: Input = Input {
    path:
        "vllm_omni.model_executor.stage_input_processors.higgs_audio_v3.talker2code2wav_token_only",
    construct: audio::higgs_input,
    calls: AtomicU64::new(0),
};

static INDEX_INPUT: Input = Input {
    path: "vllm_omni.model_executor.stage_input_processors.indextts2.talker2s2mel_token_only",
    construct: audio::index_input,
    calls: AtomicU64::new(0),
};

static CONFUCIUS_INPUT: Input = Input {
    path:
        "vllm_omni.model_executor.stage_input_processors.confucius4_tts.talker2decoder_token_only",
    construct: audio::confucius_input,
    calls: AtomicU64::new(0),
};

const EDGES: &[Edge] = &[
    codec("vllm_omni.model_executor.stage_input_processors.indextts2.talker2s2mel_full_payload",audio::index,"indextts2_talker","indextts2_s2mel_decoder",Some(&INDEX_INPUT)),
    codec("vllm_omni.model_executor.stage_input_processors.indextts2.talker2s2mel_full_payload",audio::index,"indextts2_5_talker","indextts2_5_s2mel_decoder",Some(&INDEX_INPUT)),
    codec("vllm_omni.model_executor.stage_input_processors.confucius4_tts.talker2decoder_full_payload",audio::confucius,"confucius4_tts_talker","confucius4_tts_decoder",Some(&CONFUCIUS_INPUT)),
    codec("vllm_omni.model_executor.stage_input_processors.higgs_audio_v2.talker2code2wav_async_chunk", audio::higgs_v2, "higgs_audio_v2", "code2wav", None),
    codec("vllm_omni.model_executor.stage_input_processors.higgs_audio_v3.talker2code2wav_async_chunk", audio::higgs_v3, "higgs_audio_v3", "code2wav", None),
    codec("vllm_omni.model_executor.stage_input_processors.higgs_audio_v3.talker2code2wav_full_payload", audio::higgs_full, "higgs_audio_v3", "code2wav", Some(&HIGGS_INPUT)),
    codec("vllm_omni.model_executor.stage_input_processors.audex.thinker2code2wav_async_chunk", audio::audex_stream, "audex_omni", "audex_code2wav", None),
    codec("vllm_omni.model_executor.stage_input_processors.audex.thinker2code2wav_full_payload", audio::audex_full, "audex_omni", "audex_code2wav", Some(&AUDEX_INPUT)),
    codec("vllm_omni.model_executor.stage_input_processors.audex.thinker2code2wav_async_chunk", audio::audex_stream, "audex_thinker", "audex_code2wav", None),
    codec("vllm_omni.model_executor.stage_input_processors.audex.thinker2code2wav_full_payload", audio::audex_full, "audex_thinker", "audex_code2wav", Some(&AUDEX_INPUT)),
    codec("vllm_omni.model_executor.stage_input_processors.audex.thinker2xcodec_full_payload", audio::xcodec, "audex_tta_thinker", "audex_xcodec", Some(&AUDEX_INPUT)),
    codec("vllm_omni.model_executor.stage_input_processors.mimo_audio.llm2code2wav_async_chunk", audio::mimo_stream, "fused_thinker_talker", "code2wav", None),
    codec("vllm_omni.model_executor.stage_input_processors.mimo_audio.llm2code2wav_full_payload", audio::mimo_full, "fused_thinker_talker", "code2wav", Some(&MIMO_INPUT)),
    codec("vllm_omni.model_executor.stage_input_processors.personaplex.talker2code2wav_async_chunk", audio::persona_stream, "personaplex", "code2wav", None),
    codec("vllm_omni.model_executor.stage_input_processors.personaplex.talker2code2wav_full_payload", audio::persona_full, "personaplex", "code2wav", Some(&PERSONA_INPUT)),
    codec("vllm_omni.model_executor.stage_input_processors.lfm3_omni.temporal_to_codec_async_chunk", audio::liquid, "lfm3_temporal", "lfm3_code2wav", None),
    codec("vllm_omni.model_executor.stage_input_processors.lfm3_omni.temporal_to_codec_full_payload", audio::liquid_full, "lfm3_temporal", "lfm3_code2wav", Some(&LIQUID_INPUT)),
    codec("vllm_omni.model_executor.stage_input_processors.covo_audio.llm2code2wav_full_payload", audio::covo_full, "fused_thinker_talker", "code2wav", Some(&COVO_INPUT)),
    codec("vllm_omni.model_executor.stage_input_processors.breeze_tts_2.talker2code2wav_async_chunk", audio::breeze, "breeze_tts_2", "breeze_tts_2_codec", None),
    codec("vllm_omni.model_executor.stage_input_processors.audio8_tts.slow_ar_to_codec_decoder_async_chunk", audio::audio8, "audio8_tts_slow_ar", "audio8_tts_codec_decoder", None),
    codec("vllm_omni.model_executor.stage_input_processors.fish_omni.fish_omni_to_dac_decoder_async_chunk", audio::fish_omni, "fish_omni", "dac_decoder", None),
    codec("vllm_omni.model_executor.stage_input_processors.fish_speech.slow_ar_to_dac_decoder_async_chunk", audio::fish_speech, "fish_speech_slow_ar", "dac_decoder", None),
    codec("vllm_omni.model_executor.stage_input_processors.voxtral_tts.generator2tokenizer_async_chunk", audio::voxtral, "audio_generation", "audio_tokenizer", None),
    Edge {
        path: "vllm_omni.model_executor.stage_input_processors.qwen3_tts.talker2code2wav_async_chunk",
        construct: tts::stream,
        streaming: true,
        from: TTS,
        to: CODE2WAV,
        input: None,
        can_start: true,
        can_end: true,
    },
    Edge {
        path: "vllm_omni.model_executor.stage_input_processors.qwen3_tts.talker2code2wav_full_payload",
        construct: tts::full,
        streaming: false,
        from: TTS,
        to: CODE2WAV,
        input: Some(&TTS_INPUT),
        can_start: true,
        can_end: true,
    },
    Edge {
        path: "vllm_omni.model_executor.stage_input_processors.qwen3_omni.thinker2talker_async_chunk",
        construct: omni::construct,
        streaming: true,
        from: THINKER,
        to: TALKER,
        input: None,
        can_start: true,
        can_end: false,
    },
    Edge {
        path: "vllm_omni.model_executor.stage_input_processors.qwen3_omni.thinker2talker_full_payload",
        construct: omni::construct,
        streaming: false,
        from: THINKER,
        to: TALKER,
        input: Some(&OMNI_INPUT),
        can_start: true,
        can_end: false,
    },
    Edge {
        path: "vllm_omni.model_executor.stage_input_processors.qwen3_omni.talker2code2wav_async_chunk",
        construct: omni::construct,
        streaming: true,
        from: TALKER,
        to: CODE2WAV,
        input: None,
        can_start: false,
        can_end: true,
    },
    Edge {
        path: "vllm_omni.model_executor.stage_input_processors.qwen3_omni.talker2code2wav_full_payload",
        construct: omni::construct,
        streaming: false,
        from: TALKER,
        to: CODE2WAV,
        input: None,
        can_start: false,
        can_end: true,
    },
];

#[pyfunction]
pub(super) fn policy_hooks() -> HashMap<&'static str, &'static str> {
    let mut hooks = HashMap::new();
    for edge in EDGES {
        hooks.insert(edge.path, if edge.streaming { "stream" } else { "full" });
        if let Some(input) = edge.input {
            hooks.insert(input.path, "input");
        }
    }
    hooks
}

pub(super) fn input(path: &str) -> PyResult<&'static Input> {
    EDGES
        .iter()
        .filter_map(|edge| edge.input)
        .find(|input| input.path == path)
        .ok_or_else(|| {
            PyValueError::new_err(format!(
                "Unsupported rust_full stage input processor {path:?}"
            ))
        })
}

/// The direct producer ABI predates model_stage and worker_type. Older
/// harnesses may omit those, but an engine-created StageRoute always supplies
/// both names and the complete graph check below also verifies its neighbors.
pub(super) fn resolve(
    stage: u32,
    model: Option<&str>,
    worker: Option<&str>,
    streaming: bool,
    processor: Option<&str>,
) -> PyResult<Option<&'static Edge>> {
    let matches = |role: Role| {
        model.is_none_or(|name| role.0 == name) && worker.is_none_or(|kind| role.1 == kind)
    };
    if let Some(path) = processor {
        // Several checkpoints reuse one processor under different stage
        // names. Resolve the exact role before validating its neighbours.
        let mut candidates = EDGES.iter().filter(|edge| edge.path == path);
        let first = candidates.next().ok_or_else(|| {
            PyValueError::new_err(format!("Unsupported rust_full producer processor {path:?}"))
        })?;
        let edge = std::iter::once(first)
            .chain(candidates)
            .find(|edge| edge.streaming == streaming && matches(edge.from))
            .unwrap_or(first);
        if stage == u32::MAX
            || edge.streaming != streaming
            || !matches(edge.from)
            || (stage == 0 && !edge.can_start)
            || (stage != 0
                && !EDGES
                    .iter()
                    .any(|prior| prior.streaming == streaming && prior.to == edge.from))
        {
            return Err(PyValueError::new_err(format!(
                "Invalid rust_full processor {path:?} for stage {stage} or streaming mode"
            )));
        }
        return Ok(Some(edge));
    }
    if stage == 0
        || (model.is_none() && worker.is_none() && stage < 2)
        || !EDGES
            .iter()
            .any(|edge| edge.can_end && edge.streaming == streaming && matches(edge.to))
    {
        return Err(PyValueError::new_err(format!(
            "Missing rust_full producer for non-terminal stage {stage}"
        )));
    }
    Ok(None)
}

#[pyclass(frozen, module = "_omni_shm")]
pub(super) struct StageRoute {
    #[pyo3(get)]
    stage: u32,
    #[pyo3(get)]
    model_stage: String,
    #[pyo3(get)]
    worker_type: String,
    #[pyo3(get)]
    async_chunk: bool,
    edge: Option<&'static Edge>,
}

#[pymethods]
impl StageRoute {
    #[new]
    #[pyo3(signature=(stage, model_stage, worker_type, async_chunk, processor))]
    fn new(
        stage: u32,
        model_stage: String,
        worker_type: String,
        async_chunk: bool,
        processor: Option<&str>,
    ) -> PyResult<Self> {
        let edge = resolve(
            stage,
            Some(&model_stage),
            Some(&worker_type),
            async_chunk,
            processor,
        )?;
        Ok(Self {
            stage,
            model_stage,
            worker_type,
            async_chunk,
            edge,
        })
    }

    #[getter]
    fn inbound(&self) -> Option<(u32, u32)> {
        self.stage.checked_sub(1).map(|source| (source, self.stage))
    }

    #[getter]
    fn outbound(&self) -> Option<(u32, u32)> {
        self.edge.map(|_| (self.stage, self.stage + 1))
    }

    #[getter]
    fn processor(&self) -> Option<&'static str> {
        self.edge.map(|edge| edge.path)
    }

    fn owners(&self) -> HashMap<&'static str, &'static str> {
        let send = if self.edge.is_some() { "rust" } else { "none" };
        let recv = if self.stage > 0 { "rust" } else { "none" };
        HashMap::from([
            (
                "snapshot",
                if self.worker_type == "ar" {
                    send
                } else {
                    "none"
                },
            ),
            ("build", send),
            ("encode", send),
            ("publish", send),
            ("receive", recv),
            ("decode", recv),
            ("aggregate", recv),
            ("output", "rust"),
        ])
    }
}

#[pyfunction]
pub(super) fn check_topology(
    routes: Vec<Py<StageRoute>>,
    sources: Vec<Vec<u32>>,
    inputs: Vec<Option<String>>,
) -> PyResult<()> {
    if routes.len() < 2 || sources.len() != routes.len() || inputs.len() != routes.len() {
        return Err(PyValueError::new_err(
            "rust_full requires complete multi-stage topology",
        ));
    }
    for (index, item) in routes.iter().enumerate() {
        let stage = item.get();
        let expected_source = stage.inbound().map(|(source, _)| source);
        if stage.stage as usize != index
            || sources[index].iter().copied().ne(expected_source)
            || (index + 1 < routes.len()) != stage.edge.is_some()
        {
            return Err(PyValueError::new_err(format!(
                "rust_full requires consecutive single-source edges at stage {index}"
            )));
        }
        let previous = index.checked_sub(1).and_then(|i| routes[i].get().edge);
        if previous.is_some_and(|edge| {
            edge.to != (&stage.model_stage, &stage.worker_type)
                || edge.streaming != stage.async_chunk
                || (!edge.can_end && stage.edge.is_none())
        }) || inputs[index].as_deref() != previous.and_then(|edge| edge.input).map(|h| h.path)
        {
            return Err(PyValueError::new_err(format!(
                "rust_full incompatible incoming processor, mode or role at stage {index}"
            )));
        }
    }
    Ok(())
}
