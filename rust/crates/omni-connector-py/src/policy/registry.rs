// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Explicit compiled hooks and their endpoint contracts. Only the scheduler
//! knows the resolved pipeline, so it verifies the complete directed graph
//! before admission. Each worker also validates its local role independently.

pub(super) mod default_input;
mod graph;
pub(super) mod replica;
mod request;
use super::*;
use graph::Projection;
pub(crate) use request::RequestEdge;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

type Role = (&'static str, &'static str);
type Factory = fn(&str, Config<'_, '_>) -> PyResult<Box<dyn StagePolicy>>;

pub(super) struct Input {
    pub(super) path: &'static str,
    pub(super) construct: fn() -> Box<dyn InputTransform>,
    pub(super) outcomes: InputCounts,
}

impl Input {
    const fn new(path: &'static str, construct: fn() -> Box<dyn InputTransform>) -> Self {
        Self {
            path,
            construct,
            outcomes: InputCounts::new(),
        }
    }
}

pub(super) struct InputCounts {
    calls: AtomicU64,
    succeeded: AtomicU64,
    errors: AtomicU64,
}

impl InputCounts {
    const fn new() -> Self {
        Self {
            calls: AtomicU64::new(0),
            succeeded: AtomicU64::new(0),
            errors: AtomicU64::new(0),
        }
    }

    pub(super) fn count(&self) {
        self.calls.fetch_add(1, Relaxed);
    }

    pub(super) fn record(&self, success: bool) {
        let counter = if success {
            &self.succeeded
        } else {
            &self.errors
        };
        counter.fetch_add(1, Relaxed);
    }

    fn counts(&self) -> HashMap<&'static str, u64> {
        HashMap::from([
            ("attempts", self.calls.load(Relaxed)),
            ("succeeded", self.succeeded.load(Relaxed)),
            ("errors", self.errors.load(Relaxed)),
        ])
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Full,
    Stream,
}

impl Mode {
    fn streaming(self) -> bool {
        self == Self::Stream
    }
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Context {
    Stateless,
    Segment,
    Utterance,
    Model,
    Hf,
    Diffusion,
}

pub(super) struct Builder {
    pub(super) path: &'static str,
    pub(super) construct: Factory,
    input: Option<&'static Input>,
}

enum Carrier {
    Worker(Builder),
    Engine {
        input: &'static Input,
        context: Context,
        target_mode: Mode,
        distance: u32,
        multimodal: bool,
    },
}

struct Edge {
    from: Role,
    to: Role,
    mode: Mode,
    carrier: Carrier,
    can_start: bool,
    can_end: bool,
}

impl Edge {
    // Several three-stage models use identical roles. Both processors
    // must be registered and belong to the same model module.
    fn compatible_talker(&self, next: Option<&str>) -> bool {
        if self.from != THINKER || self.to != TALKER {
            return true;
        }
        let current = self
            .worker()
            .map(|b| b.path)
            .or_else(|| self.input().map(|i| i.path));
        current.zip(next).is_some_and(|(a, b)| {
            a.rsplit_once('.')
                .zip(b.rsplit_once('.'))
                .is_some_and(|((left, _), (right, _))| left == right)
        })
    }

    fn target_mode(&self) -> Mode {
        match self.carrier {
            Carrier::Worker(_) => self.mode,
            Carrier::Engine { target_mode, .. } => target_mode,
        }
    }

    fn worker(&self) -> Option<&Builder> {
        match &self.carrier {
            Carrier::Worker(builder) => Some(builder),
            Carrier::Engine { .. } => None,
        }
    }

    fn input(&self) -> Option<&'static Input> {
        match &self.carrier {
            Carrier::Worker(builder) => builder.input,
            Carrier::Engine { input, .. } => Some(input),
        }
    }

    fn context(&self) -> Option<Context> {
        match &self.carrier {
            Carrier::Engine { context, .. } => Some(*context),
            Carrier::Worker(_) => None,
        }
    }
}

const QWEN3_CODEC_FULL: &str =
    "vllm_omni.model_executor.stage_input_processors.qwen3_omni.talker2code2wav_full_payload";
const QWEN3_STREAM: &str =
    "vllm_omni.model_executor.stage_input_processors.qwen3_omni.thinker2talker_async_chunk";
const THINKER: Role = ("thinker", "ar");
const TALKER: Role = ("talker", "ar");
const TTS: Role = ("qwen3_tts", "ar");
const CODE2WAV: Role = ("code2wav", "generation");

const fn codec(
    mode: Mode,
    path: &'static str,
    construct: Factory,
    source: &'static str,
    target: &'static str,
    input: Option<&'static Input>,
) -> Edge {
    Edge {
        mode,
        from: (source, "ar"),
        to: (target, "generation"),
        carrier: Carrier::Worker(Builder {
            path,
            construct,
            input,
        }),
        can_start: true,
        can_end: true,
    }
}

const fn engine_prompt(source: &'static str, target: &'static str, input: &'static Input) -> Edge {
    Edge {
        mode: Mode::Full,
        from: (source, "ar"),
        to: (target, "generation"),
        carrier: Carrier::Engine {
            input,
            context: Context::Stateless,
            target_mode: Mode::Full,
            distance: 1,
            multimodal: false,
        },
        can_start: true,
        can_end: true,
    }
}

const JOY: Role = ("joyvl", "ar");
const ASR: Role = ("asr", "ar");
const AURA: Role = ("aura", "ar");
const JUDGE: Role = ("response_judge", "ar");

const fn engine_bridge(
    roles: (Role, Role),
    modes: (Mode, Mode),
    input: &'static Input,
    context: Context,
    multimodal: bool,
    can_start: bool,
) -> Edge {
    Edge {
        from: roles.0,
        to: roles.1,
        mode: modes.0,
        carrier: Carrier::Engine {
            input,
            context,
            target_mode: modes.1,
            distance: 1,
            multimodal,
        },
        can_start,
        can_end: false,
    }
}
static ASR_TO_JOY: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.joyai_vl_interaction.asr_to_joyai",
    bridge::joyai::asr,
);
static JOY_TO_TTS: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.joyai_vl_interaction.joyai_action_to_tts",
    bridge::joyai::talker,
);
static ASR_TO_JUDGE: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.aura_omni.asr2judge",
    bridge::aura::judge::before,
);
static JUDGE_TO_AURA: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.aura_omni.judge2aura",
    bridge::aura::judge::after,
);
static ASR_TO_AURA: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.aura_omni.asr2aura",
    bridge::aura::asr,
);
static AURA_TO_TTS: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.aura_omni.aura2tts",
    bridge::aura::speech,
);

const fn fish_prompt(mode: Mode, target: &'static str, input: &'static Input) -> Edge {
    Edge {
        mode,
        from: THINKER,
        to: (target, "ar"),
        carrier: Carrier::Engine {
            input,
            context: Context::Utterance,
            target_mode: mode,
            distance: 2,
            multimodal: false,
        },
        can_start: true,
        can_end: false,
    }
}

static FISH_S2: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.fish_realtime.thinker2s2pro",
    bridge::fish::s2,
);
static FISH_DRAMA: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.fish_realtime.thinker2drama3",
    bridge::fish::drama,
);
static FISH_QWEN: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.fish_realtime.thinker2qwen3tts",
    bridge::fish::qwen,
);

static NVC_THINKER_INPUT: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.nemotron_voicechat.thinker2talker_token_only",
    nemotron::thinker_input,
);
static NVC_TALKER_INPUT: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.nemotron_voicechat.talker2code2wav_token_only",
    nemotron::talker_input,
);
static QWEN25_THINKER_INPUT: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.qwen2_5_omni.thinker2talker_token_only",
    qwen25::thinker_input,
);
static QWEN25_TALKER_INPUT: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.qwen2_5_omni.talker2code2wav_token_only",
    qwen25::talker_input,
);

static OMNI_INPUT: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.qwen3_omni.thinker2talker_token_only",
    omni::input,
);
static TTS_INPUT: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.qwen3_tts.talker2code2wav_token_only",
    tts::input,
);
static LIQUID_INPUT: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.lfm3_omni.temporal_to_codec_token_only",
    audio::liquid_input,
);
static COVO_INPUT: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.covo_audio.llm2code2wav_token_only",
    audio::covo_input,
);
static AUDEX_INPUT: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.audex.thinker2code2wav_token_only",
    audio::audex_input,
);
static MIMO_INPUT: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.mimo_audio.llm2code2wav_token_only",
    audio::mimo_input,
);
static PERSONA_INPUT: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.personaplex.talker2code2wav_token_only",
    audio::persona_input,
);
static HIGGS_INPUT: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.higgs_audio_v3.talker2code2wav_token_only",
    audio::higgs_input,
);
static INDEX_INPUT: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.indextts2.talker2s2mel_token_only",
    audio::index_input,
);
static CONFUCIUS_INPUT: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.confucius4_tts.talker2decoder_token_only",
    audio::confucius_input,
);
static HIGGS_V2_INPUT: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.higgs_audio_v2.talker2code2wav",
    audio::higgs_v2_input,
);

const STEP_STREAM: &str =
    "vllm_omni.model_executor.stage_input_processors.step_audio2.thinker2token2wav_async_chunk";
const MING3_STREAM: &str =
    "vllm_omni.model_executor.stage_input_processors.ming3_audio.thinker2talker_async_chunk";

static STEP_INPUT: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.step_audio2.thinker2token2wav",
    audio::samples::step_input,
);
static CHATTER_INPUT: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.chatterbox.t3_to_s3gen",
    audio::samples::chatter_input,
);
static ACE_INPUT: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.ace_music_flash.ar2acoustic",
    audio::samples::ace_input,
);

static COSY_INPUT: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.cosyvoice3.text2flow_token_only",
    audio::samples::cosy_input,
);

static GLM_INPUT: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.glm_tts.ar_to_dit",
    audio::samples::glm_input,
);
static MING3_INPUT: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.ming3_audio.thinker2talker_token_only",
    bridge::ming::input,
);
static MING_FLASH_INPUT: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.ming_flash_omni.thinker2talker_token_only",
    bridge::ming::input,
);
static MISO_INPUT: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.miso_tts.talker2mimi_token_only",
    audio::miso_input,
);
static MING_INPUT: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.ming_tts.llm2audio_vae",
    audio::samples::ming_input,
);

static MOSS_INPUT: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.moss_tts.talker2codec",
    audio::moss_input,
);

static MUSIC3_INPUT: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.minimax_music3.ar2acoustic",
    audio::music3_input,
);

static H3_ENCODER: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.minimax_h3.encoder2diffusion",
    diffusion::encoder,
);
static H3_DECODER: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.minimax_h3.diffusion2decoder",
    diffusion::decoder,
);
static DIFFUSION_INPUT: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.diffusion_disagg.diffusion_stage_handoff",
    diffusion::wan,
);
const DIT: Role = ("dit", "diffusion");
const TEXT_ENCODER: Role = ("text_encode", "diffusion");
const DENOISE: Role = ("denoise", "diffusion");

// Request-level transforms have no ordered data-plane endpoint. The
// source may deliver a KV prefix through its separate cache manager.
const fn request_prompt(
    source: &'static str,
    target: &'static str,
    input: &'static Input,
    multimodal: bool,
) -> Edge {
    Edge {
        from: (source, "ar"),
        to: (target, "diffusion"),
        mode: Mode::Full,
        can_start: true,
        can_end: true,
        carrier: Carrier::Engine {
            input,
            context: Context::Diffusion,
            target_mode: Mode::Full,
            distance: 1,
            multimodal,
        },
    }
}

static ALPAMAYO: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.alpamayo2.reasoning2expert",
    || Box::new(diffusion::inputs::Adapter::Alpamayo),
);
static AUK: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.auk.encoder2dit",
    || Box::new(diffusion::inputs::Adapter::Auk),
);
static GLM: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.glm_image.ar2diffusion",
    || Box::new(diffusion::inputs::Adapter::Glm),
);
static HUNYUAN: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.hunyuan_image3.ar2diffusion",
    || Box::new(diffusion::inputs::Adapter::Hunyuan),
);
static MING_IMAGE: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.ming_image.thinker2image",
    || Box::new(diffusion::inputs::Adapter::MingImage),
);
static MING_FLASH: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.ming_flash_omni.thinker2imagegen",
    || Box::new(diffusion::inputs::Adapter::MingFlash),
);
static MAMMOTH: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.mammoth_moda2.ar2diffusion",
    || Box::new(diffusion::inputs::Adapter::Mammoth),
);

// These prompts travel through the engine. Any explicit worker
// publication is owned by the diffusion stage's synchronous session.
const fn diffusion_prompt(
    from: Role,
    to: Role,
    input: &'static Input,
    can_start: bool,
    can_end: bool,
) -> Edge {
    Edge {
        from,
        to,
        mode: Mode::Full,
        can_start,
        can_end,
        carrier: Carrier::Engine {
            input,
            context: Context::Stateless,
            target_mode: Mode::Full,
            distance: 1,
            multimodal: false,
        },
    }
}

const LANGUAGE: Role = ("llm", "ar");
static MINI45: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.minicpmo_4_5_omni.llm2tts",
    minicpm::language::four,
);
static MINI55: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.minicpmo_5_5.llm2tts",
    minicpm::language::five,
);

const MINI_TTS: Role = ("tts", "ar");
static MINI_INPUT: Input = Input::new(
    "vllm_omni.model_executor.stage_input_processors.minicpmo_4_5_omni.tts2code2wav_token_only",
    minicpm::input,
);

const fn mini_codec(mode: Mode, path: &'static str, input: Option<&'static Input>) -> Edge {
    Edge {
        from: MINI_TTS,
        to: CODE2WAV,
        mode,
        carrier: Carrier::Worker(Builder {
            path,
            construct: minicpm::construct,
            input,
        }),
        can_start: false,
        can_end: true,
    }
}

static EDGES: &[Edge] = &[
    engine_bridge((LANGUAGE, MINI_TTS), (Mode::Full, Mode::Full), &MINI45, Context::Segment, false, true),
    engine_bridge((LANGUAGE, MINI_TTS), (Mode::Stream, Mode::Stream), &MINI45, Context::Segment, false, true),
    engine_bridge((LANGUAGE, MINI_TTS), (Mode::Full, Mode::Full), &MINI55, Context::Segment, false, true),
    engine_bridge((LANGUAGE, MINI_TTS), (Mode::Stream, Mode::Stream), &MINI55, Context::Segment, false, true),
    mini_codec(Mode::Full, minicpm::FULL, Some(&MINI_INPUT)),
    mini_codec(Mode::Stream, minicpm::STREAM, None),
    mini_codec(Mode::Stream, minicpm::UNIT, None),
    engine_bridge((ASR, JOY), (Mode::Full, Mode::Full), &ASR_TO_JOY, Context::Model, true, true),
    engine_bridge((ASR, JOY), (Mode::Stream, Mode::Stream), &ASR_TO_JOY, Context::Model, true, true),
    engine_bridge((JOY, TTS), (Mode::Full, Mode::Full), &JOY_TO_TTS, Context::Model, false, true),
    engine_bridge((JOY, TTS), (Mode::Stream, Mode::Stream), &JOY_TO_TTS, Context::Model, false, true),
    engine_bridge((ASR, JUDGE), (Mode::Full, Mode::Full), &ASR_TO_JUDGE, Context::Model, false, true),
    engine_bridge((ASR, JUDGE), (Mode::Stream, Mode::Stream), &ASR_TO_JUDGE, Context::Model, false, true),
    engine_bridge((JUDGE, AURA), (Mode::Full, Mode::Full), &JUDGE_TO_AURA, Context::Model, true, false),
    engine_bridge((JUDGE, AURA), (Mode::Stream, Mode::Stream), &JUDGE_TO_AURA, Context::Model, true, false),
    engine_bridge((ASR, AURA), (Mode::Full, Mode::Full), &ASR_TO_AURA, Context::Model, true, true),
    engine_bridge((ASR, AURA), (Mode::Stream, Mode::Stream), &ASR_TO_AURA, Context::Model, true, true),
    engine_bridge((AURA, TTS), (Mode::Full, Mode::Full), &AURA_TO_TTS, Context::Utterance, false, false),
    engine_bridge((AURA, TTS), (Mode::Stream, Mode::Stream), &AURA_TO_TTS, Context::Utterance, false, false),
    engine_bridge((AURA, TTS), (Mode::Full, Mode::Stream), &AURA_TO_TTS, Context::Utterance, false, false),
    fish_prompt(Mode::Stream, "fish_speech_slow_ar", &FISH_S2),
    fish_prompt(Mode::Stream, "drama3_tts", &FISH_DRAMA),
    fish_prompt(Mode::Stream, "qwen3_tts", &FISH_QWEN),
    fish_prompt(Mode::Full, "qwen3_tts", &FISH_QWEN),
    Edge {
        from: ("drama3_tts", "ar"),
        to: ("dac_decoder", "generation"),
        mode: Mode::Stream,
        can_start: false,
        can_end: true,
        carrier: Carrier::Worker(Builder {
            path: "vllm_omni.model_executor.stage_input_processors.fish_omni.fish_omni_to_dac_decoder_async_chunk",
            construct: audio::fish_omni,
            input: None,
        }),
    },
    engine_prompt("minimax_music3_ar", "minimax_music3_acoustic", &MUSIC3_INPUT),
    codec(
        Mode::Stream,
        "vllm_omni.model_executor.stage_input_processors.minimax_music3.ar2acoustic_async_chunk",
        audio::music3_stream,
        "minimax_music3_ar",
        "minimax_music3_acoustic",
        None,
    ),
    engine_prompt("moss_tts", "moss_tts_codec", &MOSS_INPUT),
    engine_prompt("moss_tts_local", "moss_tts_local_codec", &MOSS_INPUT),
    codec(
        Mode::Stream,
        "vllm_omni.model_executor.stage_input_processors.moss_tts.talker2codec_delay_async_chunk",
        audio::moss_delay,
        "moss_tts",
        "moss_tts_codec",
        None,
    ),
    codec(
        Mode::Stream,
        "vllm_omni.model_executor.stage_input_processors.moss_tts.talker2codec_raw_async_chunk",
        audio::moss_raw,
        "moss_tts",
        "moss_tts_codec",
        None,
    ),
    codec(
        Mode::Stream,
        "vllm_omni.model_executor.stage_input_processors.moss_tts.talker2codec_raw_async_chunk",
        audio::moss_raw,
        "moss_tts_local",
        "moss_tts_local_codec",
        None,
    ),
    engine_prompt("glm_tts", "glm_tts_dit", &GLM_INPUT),
    codec(
        Mode::Stream,
        "vllm_omni.model_executor.stage_input_processors.glm_tts.ar_to_dit_async_chunk",
        audio::samples::glm_stream,
        "glm_tts",
        "glm_tts_dit",
        None,
    ),
    codec(
        Mode::Stream,
        "vllm_omni.model_executor.stage_input_processors.miso_tts.talker2mimi_async_chunk",
        audio::miso_stream,
        "miso_tts",
        "mimi",
        Some(&MISO_INPUT),
    ),
    codec(
        Mode::Full,
        "vllm_omni.model_executor.stage_input_processors.miso_tts.talker2mimi_full_payload",
        audio::miso_full,
        "miso_tts",
        "mimi",
        Some(&MISO_INPUT),
    ),
    engine_prompt("thinker", "ming_tts", &MING_FLASH_INPUT),
    engine_prompt("thinker", "ming3_tts", &MING3_INPUT),
    codec(
        Mode::Stream,
        MING3_STREAM,
        bridge::ming::stream,
        "thinker",
        "ming3_tts",
        None,
    ),
    engine_prompt("llm", "audio_vae", &MING_INPUT),
    codec(
        Mode::Stream,
        "vllm_omni.model_executor.stage_input_processors.ming_tts.llm2audio_vae_async_chunk",
        audio::samples::ming_stream,
        "llm",
        "audio_vae",
        None,
    ),
    codec(
        Mode::Full,
        "vllm_omni.model_executor.stage_input_processors.cosyvoice3.text2flow_full_payload",
        audio::samples::cosy_full,
        "cosyvoice3_talker",
        "cosyvoice3_code2wav",
        Some(&COSY_INPUT),
    ),
    codec(
        Mode::Stream,
        "vllm_omni.model_executor.stage_input_processors.cosyvoice3.talker2code2wav_async_chunk",
        audio::samples::cosy_stream,
        "cosyvoice3_talker",
        "cosyvoice3_code2wav",
        None,
    ),
    engine_prompt("step_audio2_thinker", "token2wav", &STEP_INPUT),
    codec(
        Mode::Stream,
        STEP_STREAM,
        audio::samples::step_stream,
        "step_audio2_thinker",
        "token2wav",
        None,
    ),
    engine_prompt("chatterbox_original_t3", "chatterbox_s3gen", &CHATTER_INPUT),
    codec(
        Mode::Stream,
        "vllm_omni.model_executor.stage_input_processors.chatterbox.t3_to_s3gen_async_chunk",
        audio::samples::chatter_stream,
        "chatterbox_original_t3",
        "chatterbox_s3gen",
        None,
    ),
    engine_prompt("ace_music_flash_ar", "ace_music_flash_acoustic", &ACE_INPUT),
    codec(
        Mode::Stream,
        "vllm_omni.model_executor.stage_input_processors.ace_music_flash.ar2acoustic_async_chunk",
        audio::samples::ace_stream,
        "ace_music_flash_ar",
        "ace_music_flash_acoustic",
        None,
    ),
    codec(
        Mode::Full,
        "vllm_omni.model_executor.stage_input_processors.indextts2.talker2s2mel_full_payload",
        audio::index,
        "indextts2_talker",
        "indextts2_s2mel_decoder",
        Some(&INDEX_INPUT),
    ),
    codec(
        Mode::Full,
        "vllm_omni.model_executor.stage_input_processors.indextts2.talker2s2mel_full_payload",
        audio::index,
        "indextts2_5_talker",
        "indextts2_5_s2mel_decoder",
        Some(&INDEX_INPUT),
    ),
    codec(
        Mode::Full,
        "vllm_omni.model_executor.stage_input_processors.confucius4_tts.talker2decoder_full_payload",
        audio::confucius,
        "confucius4_tts_talker",
        "confucius4_tts_decoder",
        Some(&CONFUCIUS_INPUT),
    ),
    codec(
        Mode::Stream,
        "vllm_omni.model_executor.stage_input_processors.higgs_audio_v2.talker2code2wav_async_chunk",
        audio::higgs_v2,
        "higgs_audio_v2",
        "code2wav",
        None,
    ),
    codec(
        Mode::Stream,
        "vllm_omni.model_executor.stage_input_processors.higgs_audio_v3.talker2code2wav_async_chunk",
        audio::higgs_v3,
        "higgs_audio_v3",
        "code2wav",
        None,
    ),
    codec(
        Mode::Full,
        "vllm_omni.model_executor.stage_input_processors.higgs_audio_v3.talker2code2wav_full_payload",
        audio::higgs_full,
        "higgs_audio_v3",
        "code2wav",
        Some(&HIGGS_INPUT),
    ),
    codec(
        Mode::Stream,
        "vllm_omni.model_executor.stage_input_processors.audex.thinker2code2wav_async_chunk",
        audio::audex_stream,
        "audex_omni",
        "audex_code2wav",
        None,
    ),
    codec(
        Mode::Full,
        "vllm_omni.model_executor.stage_input_processors.audex.thinker2code2wav_full_payload",
        audio::audex_full,
        "audex_omni",
        "audex_code2wav",
        Some(&AUDEX_INPUT),
    ),
    codec(
        Mode::Stream,
        "vllm_omni.model_executor.stage_input_processors.audex.thinker2code2wav_async_chunk",
        audio::audex_stream,
        "audex_thinker",
        "audex_code2wav",
        None,
    ),
    codec(
        Mode::Full,
        "vllm_omni.model_executor.stage_input_processors.audex.thinker2code2wav_full_payload",
        audio::audex_full,
        "audex_thinker",
        "audex_code2wav",
        Some(&AUDEX_INPUT),
    ),
    codec(
        Mode::Full,
        "vllm_omni.model_executor.stage_input_processors.audex.thinker2xcodec_full_payload",
        audio::xcodec,
        "audex_tta_thinker",
        "audex_xcodec",
        Some(&AUDEX_INPUT),
    ),
    codec(
        Mode::Stream,
        "vllm_omni.model_executor.stage_input_processors.mimo_audio.llm2code2wav_async_chunk",
        audio::mimo_stream,
        "fused_thinker_talker",
        "code2wav",
        None,
    ),
    codec(
        Mode::Full,
        "vllm_omni.model_executor.stage_input_processors.mimo_audio.llm2code2wav_full_payload",
        audio::mimo_full,
        "fused_thinker_talker",
        "code2wav",
        Some(&MIMO_INPUT),
    ),
    codec(
        Mode::Stream,
        "vllm_omni.model_executor.stage_input_processors.personaplex.talker2code2wav_async_chunk",
        audio::persona_stream,
        "personaplex",
        "code2wav",
        None,
    ),
    codec(
        Mode::Full,
        "vllm_omni.model_executor.stage_input_processors.personaplex.talker2code2wav_full_payload",
        audio::persona_full,
        "personaplex",
        "code2wav",
        Some(&PERSONA_INPUT),
    ),
    codec(
        Mode::Stream,
        "vllm_omni.model_executor.stage_input_processors.lfm3_omni.temporal_to_codec_async_chunk",
        audio::liquid,
        "lfm3_temporal",
        "lfm3_code2wav",
        None,
    ),
    codec(
        Mode::Full,
        "vllm_omni.model_executor.stage_input_processors.lfm3_omni.temporal_to_codec_full_payload",
        audio::liquid_full,
        "lfm3_temporal",
        "lfm3_code2wav",
        Some(&LIQUID_INPUT),
    ),
    codec(
        Mode::Full,
        "vllm_omni.model_executor.stage_input_processors.covo_audio.llm2code2wav_full_payload",
        audio::covo_full,
        "fused_thinker_talker",
        "code2wav",
        Some(&COVO_INPUT),
    ),
    codec(
        Mode::Stream,
        "vllm_omni.model_executor.stage_input_processors.breeze_tts_2.talker2code2wav_async_chunk",
        audio::breeze,
        "breeze_tts_2",
        "breeze_tts_2_codec",
        None,
    ),
    codec(
        Mode::Stream,
        "vllm_omni.model_executor.stage_input_processors.audio8_tts.slow_ar_to_codec_decoder_async_chunk",
        audio::audio8,
        "audio8_tts_slow_ar",
        "audio8_tts_codec_decoder",
        None,
    ),
    codec(
        Mode::Stream,
        "vllm_omni.model_executor.stage_input_processors.fish_omni.fish_omni_to_dac_decoder_async_chunk",
        audio::fish_omni,
        "fish_omni",
        "dac_decoder",
        None,
    ),
    codec(
        Mode::Stream,
        "vllm_omni.model_executor.stage_input_processors.fish_speech.slow_ar_to_dac_decoder_async_chunk",
        audio::fish_speech,
        "fish_speech_slow_ar",
        "dac_decoder",
        None,
    ),
    codec(
        Mode::Stream,
        "vllm_omni.model_executor.stage_input_processors.voxtral_tts.generator2tokenizer_async_chunk",
        audio::voxtral,
        "audio_generation",
        "audio_tokenizer",
        None,
    ),
    Edge {
        from: TTS,
        to: CODE2WAV,
        mode: Mode::Stream,
        can_start: true,
        can_end: true,
        carrier: Carrier::Worker(Builder {
            path: "vllm_omni.model_executor.stage_input_processors.qwen3_tts.talker2code2wav_async_chunk",
            construct: tts::stream,
            input: None,
        }),
    },
    Edge {
        from: TTS,
        to: CODE2WAV,
        mode: Mode::Full,
        can_start: true,
        can_end: true,
        carrier: Carrier::Worker(Builder {
            path: "vllm_omni.model_executor.stage_input_processors.qwen3_tts.talker2code2wav_full_payload",
            construct: tts::full,
            input: Some(&TTS_INPUT),
        }),
    },
    engine_bridge((THINKER, TALKER), (Mode::Full, Mode::Full), &NVC_THINKER_INPUT, Context::Hf, false, true),
    Edge {
        from: THINKER,
        to: TALKER,
        mode: Mode::Stream,
        can_start: true,
        can_end: false,
        carrier: Carrier::Worker(Builder {
            path: nemotron::THINKER,
            construct: nemotron::construct,
            input: None,
        }),
    },
    Edge {
        from: TALKER,
        to: CODE2WAV,
        mode: Mode::Stream,
        can_start: false,
        can_end: true,
        carrier: Carrier::Worker(Builder {
            path: nemotron::TALKER,
            construct: nemotron::construct,
            input: None,
        }),
    },
    Edge {
        from: TALKER,
        to: CODE2WAV,
        mode: Mode::Full,
        can_start: false,
        can_end: true,
        carrier: Carrier::Worker(Builder {
            path: nemotron::FULL,
            construct: nemotron::construct,
            input: Some(&NVC_TALKER_INPUT),
        }),
    },
    Edge {
        from: THINKER,
        to: TALKER,
        mode: Mode::Full,
        can_start: true,
        can_end: false,
        carrier: Carrier::Worker(Builder {
            path: qwen25::THINKER,
            construct: qwen25::construct,
            input: Some(&QWEN25_THINKER_INPUT),
        }),
    },
    Edge {
        from: TALKER,
        to: CODE2WAV,
        mode: Mode::Full,
        can_start: false,
        can_end: true,
        carrier: Carrier::Worker(Builder {
            path: qwen25::TALKER,
            construct: qwen25::construct,
            input: Some(&QWEN25_TALKER_INPUT),
        }),
    },
    Edge {
        from: THINKER,
        to: TALKER,
        mode: Mode::Stream,
        can_start: true,
        can_end: false,
        carrier: Carrier::Worker(Builder {
            path: QWEN3_STREAM,
            construct: omni::construct,
            input: None,
        }),
    },
    Edge {
        from: THINKER,
        to: TALKER,
        mode: Mode::Full,
        can_start: true,
        can_end: false,
        carrier: Carrier::Worker(Builder {
            path: "vllm_omni.model_executor.stage_input_processors.qwen3_omni.thinker2talker_full_payload",
            construct: omni::construct,
            input: Some(&OMNI_INPUT),
        }),
    },
    Edge {
        from: TALKER,
        to: CODE2WAV,
        mode: Mode::Stream,
        can_start: false,
        can_end: true,
        carrier: Carrier::Worker(Builder {
            path: "vllm_omni.model_executor.stage_input_processors.qwen3_omni.talker2code2wav_async_chunk",
            construct: omni::construct,
            input: None,
        }),
    },
    Edge {
        from: TALKER,
        to: CODE2WAV,
        mode: Mode::Full,
        can_start: false,
        can_end: true,
        carrier: Carrier::Worker(Builder {
            path: QWEN3_CODEC_FULL,
            construct: omni::construct,
            input: None,
        }),
    },
    engine_prompt("higgs_audio_v2", "code2wav", &HIGGS_V2_INPUT),
    Edge {
        from: ("encoder","ar"),
        to: DIT,
        mode: Mode::Full,
        can_start: true,
        can_end: true,
        carrier: Carrier::Worker(Builder {
            path: "vllm_omni.model_executor.stage_input_processors.minimax_h3.encoder2diffusion_full_payload",
            construct: diffusion::builder,
            input: Some(&H3_ENCODER),
        }),
    },
    diffusion_prompt(DIT, ("vae_decode", "diffusion"), &H3_DECODER, false, true),
    diffusion_prompt(TEXT_ENCODER, DIT, &DIFFUSION_INPUT, true, true),
    diffusion_prompt(TEXT_ENCODER, DENOISE, &DIFFUSION_INPUT, true, false),
    diffusion_prompt(DENOISE, ("decode", "diffusion"), &DIFFUSION_INPUT, false, true),
    request_prompt("reasoning", "expert", &ALPAMAYO, false),
    request_prompt("encoder", "dit", &AUK, true),
    request_prompt("ar", "dit", &GLM, true),
    request_prompt("AR", "dit", &HUNYUAN, true),
    request_prompt("mllm", "dit", &MING_IMAGE, false),
    request_prompt("thinker", "dit", &MING_FLASH, false),
    request_prompt("ar", "dit", &MAMMOTH, false),
];

#[pyfunction]
pub(super) fn policy_hooks() -> HashMap<&'static str, &'static str> {
    let mut hooks = HashMap::from([(minicpm::PREWARM, "async_chunk_prewarm_payload_func")]);
    for edge in EDGES {
        if let Some(builder) = edge.worker() {
            hooks.insert(
                builder.path,
                if edge.mode.streaming() {
                    "stream"
                } else {
                    "full"
                },
            );
        }
        if let Some(input) = edge.input() {
            hooks.insert(input.path, "input");
        }
    }
    hooks
}

#[pyfunction]
pub(super) fn input_policy_counts() -> HashMap<&'static str, u64> {
    EDGES
        .iter()
        .filter_map(Edge::input)
        .map(|input| (input.path, input.outcomes.calls.load(Relaxed)))
        .collect()
}

/// Process-local counters on the orchestrator that executes input hooks.
/// Compare deltas for a run. Workers never credit these calls as transfers.
#[pyfunction]
pub(super) fn engine_edge_counts() -> HashMap<&'static str, HashMap<&'static str, u64>> {
    EDGES
        .iter()
        .filter_map(|edge| match &edge.carrier {
            Carrier::Engine { input, .. } => Some((input.path, input.outcomes.counts())),
            Carrier::Worker(_) => None,
        })
        .collect()
}

/// Only attribute a controller input to a worker builder when the registry
/// proves that this input cannot also be called by another builder.
#[pyfunction]
#[pyo3(signature=(builder,path))]
pub(super) fn worker_input_counts(
    builder: &str,
    path: Option<&str>,
) -> PyResult<HashMap<&'static str, u64>> {
    let Some(path) = path else {
        if builder != QWEN3_CODEC_FULL {
            return Err(PyValueError::new_err("unregistered default input builder"));
        }
        return Ok(default_input::OUTCOMES.counts());
    };
    let (hook, context) = input(path)?;
    if context.is_some()
        || EDGES
            .iter()
            .filter(|edge| edge.input().is_some_and(|i| i.path == path))
            .any(|edge| edge.worker().is_none_or(|worker| worker.path != builder))
    {
        return Err(PyValueError::new_err(
            "input hook is not exclusive to this worker builder",
        ));
    }
    Ok(hook.outcomes.counts())
}

pub(super) fn input(path: &str) -> PyResult<(&'static Input, Option<Context>)> {
    let mut inputs = EDGES.iter().filter_map(|edge| {
        let input = edge.input()?;
        (input.path == path).then_some((input, edge.context()))
    });
    let Some((hook, context)) = inputs.next() else {
        return Err(PyValueError::new_err(format!(
            "Unsupported rust_full stage input processor {path:?}"
        )));
    };
    // Aliases may share an input. The hook and its carrier context must
    // remain unambiguous regardless of registry order.
    if inputs.any(|(other, kind)| !std::ptr::eq(hook, other) || kind != context) {
        return Err(PyValueError::new_err(format!(
            "Ambiguous rust_full stage input processor {path:?}"
        )));
    }
    Ok((hook, context))
}

/// The direct producer ABI predates model_stage and worker_type. Only a
/// concrete worker edge may create a producer. Engine-only sources have no
/// worker builder, even though they have a logical successor.
pub(super) fn resolve(
    stage: u32,
    model: Option<&str>,
    worker: Option<&str>,
    streaming: bool,
    processor: Option<&str>,
) -> PyResult<Option<&'static Builder>> {
    let matches = |role: Role| {
        model.is_none_or(|name| name == role.0) && worker.is_none_or(|kind| kind == role.1)
    };
    if let Some(path) = processor {
        let candidates = EDGES
            .iter()
            .filter(|edge| edge.worker().is_some_and(|b| b.path == path));
        let mut known = false;
        for edge in candidates {
            known = true;
            if stage != u32::MAX
                && edge.mode.streaming() == streaming
                && matches(edge.from)
                && (if edge.from == MINI_TTS {
                    stage == 1
                } else {
                    (stage == 0 && edge.can_start)
                        || (stage != 0
                            && EDGES.iter().any(|prior| {
                                prior.target_mode() == edge.mode
                                    && prior.to == edge.from
                                    && (!matches!(
                                        prior.carrier,
                                        Carrier::Engine { distance: 2, .. }
                                    ) || stage == 2)
                            }))
                })
            {
                return Ok(edge.worker());
            }
        }
        return Err(PyValueError::new_err(if known {
            format!("Invalid rust_full processor {path:?} for stage {stage} or streaming mode")
        } else {
            format!("Unsupported rust_full producer processor {path:?}")
        }));
    }
    if stage == 0
        || (model.is_none() && worker.is_none() && stage < 2)
        || !EDGES.iter().any(|edge| {
            edge.worker().is_some()
                && edge.can_end
                && edge.mode.streaming() == streaming
                && matches(edge.to)
        })
    {
        return Err(PyValueError::new_err(format!(
            "Missing rust_full producer for non-terminal stage {stage}"
        )));
    }
    Ok(None)
}

#[pyclass(frozen, module = "_omni_shm")]
pub(crate) struct StageRoute {
    #[pyo3(get)]
    stage: u32,
    #[pyo3(get)]
    model_stage: String,
    #[pyo3(get)]
    worker_type: String,
    #[pyo3(get)]
    async_chunk: bool,
    worker: Option<&'static Builder>,
    engine_source: bool,
    engine_target: bool,
    projection: Option<Projection>,
}

#[derive(Clone, Copy, Default)]
pub(crate) enum Readiness {
    #[default]
    Codes,
    LatentWindows(audio::music3::AcousticWindows),
}

impl StageRoute {
    pub(crate) fn permits_sender(
        &self,
        stage: u32,
        processor: Option<&str>,
        width: usize,
        streaming: bool,
        direct_shm: bool,
    ) -> bool {
        self.stage == stage
            && self.async_chunk == streaming
            && self.processor() == processor
            && (self.worker_to_diffusion()
                || direct_shm && self.outbound().is_some() && self.source_tp() == Some(width))
    }

    pub(crate) fn readiness(
        &self,
        py: Python<'_>,
        stage: u32,
        worker: &str,
        streaming: bool,
    ) -> PyResult<Readiness> {
        if self.stage != stage || self.worker_type != worker || self.async_chunk != streaming {
            return Err(PyValueError::new_err(
                "rust_full receive route does not match the endpoint",
            ));
        }
        if self.inbound().is_some()
            && streaming
            && self.role() == ("minimax_music3_acoustic", "generation")
        {
            return Ok(Readiness::LatentWindows(
                audio::music3::AcousticWindows::read(py)?,
            ));
        }
        Ok(Readiness::Codes)
    }

    fn role(&self) -> (&str, &str) {
        (&self.model_stage, &self.worker_type)
    }

    fn matches_next(&self, next: &Self, hook: Option<&str>) -> bool {
        EDGES.iter().any(|edge| {
            if edge.from != self.role()
                || edge.to != next.role()
                || !edge.compatible_talker(next.processor())
                || edge.mode.streaming() != self.async_chunk
                || next.async_chunk != self.async_chunk
                || (!edge.can_start && self.stage == 0)
                || (!edge.can_end && next.logical_outbound().is_none())
                || hook != edge.input().map(|v| v.path)
            {
                return false;
            }
            match &edge.carrier {
                Carrier::Engine { .. } => self.engine_source && next.engine_target,
                Carrier::Worker(builder) => {
                    !next.engine_target && self.processor() == Some(builder.path)
                }
            }
        })
    }
}

#[pymethods]
impl StageRoute {
    #[new]
    #[pyo3(signature=(stage,model_stage,worker_type,async_chunk,processor,*,requires_full_payload_input=None,has_downstream_stages=None,graph=None,session="turn"))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        stage: u32,
        model_stage: String,
        worker_type: String,
        async_chunk: bool,
        processor: Option<&str>,
        requires_full_payload_input: Option<bool>,
        has_downstream_stages: Option<bool>,
        graph: Option<&Bound<'_, PyList>>,
        session: &str,
    ) -> PyResult<Self> {
        if let Some(nodes) = graph {
            let projection = Projection::resolve(nodes, stage)?;
            let expected = &projection.node;
            if expected.worker_type != worker_type
                || expected.model_stage != model_stage
                || expected.async_chunk != async_chunk
                || expected.processor.as_deref() != processor
                || expected.session != session
                || requires_full_payload_input != Some(expected.full)
                || has_downstream_stages != Some(expected.downstream)
            {
                return Err(PyValueError::new_err(format!(
                    "rust_full projection disagrees with local stage {stage}"
                )));
            }
            return Ok(Self {
                stage,
                model_stage,
                worker_type,
                async_chunk,
                worker: projection.outgoing.and_then(|link| link.edge.worker()),
                engine_source: projection
                    .outgoing
                    .is_some_and(|link| link.edge.worker().is_none()),
                engine_target: projection
                    .incoming
                    .is_some_and(|link| link.edge.worker().is_none()),
                projection: Some(projection),
            });
        }
        if session != "turn" {
            return Err(PyValueError::new_err(
                "rust_full requires resolved local peers for duplex",
            ));
        }
        let role = (model_stage.as_str(), worker_type.as_str());
        let engine_link = |e: &&Edge| {
            e.context() == Some(Context::Stateless) && e.mode.streaming() == async_chunk
        };
        // A processor-less source is only a candidate. Admission requires
        // matching the target role, exact transform and logical graph below.
        let engine_source = processor.is_none()
            && stage != u32::MAX
            && has_downstream_stages == Some(true)
            // The H3 decoder follows a DiT with a worker-received encoder
            // payload. A Wan terminal DiT cannot become an H3 source.
            && requires_full_payload_input == Some(role == DIT)
            && EDGES
                .iter()
                .filter(engine_link)
                .any(|e| e.from == role && (stage > 0 || e.can_start));
        let engine_target = stage > 0 && requires_full_payload_input == Some(false) && !async_chunk;
        if engine_target && !EDGES.iter().filter(engine_link).any(|e| e.to == role) {
            return Err(PyValueError::new_err(format!(
                "Missing rust_full input processor for stage {stage}"
            )));
        }
        if stage == 0 && !async_chunk && requires_full_payload_input == Some(true) {
            return Err(PyValueError::new_err(
                "stage 0 cannot require incoming full payloads",
            ));
        }
        let worker = if engine_source
            || (engine_target && processor.is_none() && has_downstream_stages == Some(false))
        {
            None
        } else {
            resolve(
                stage,
                Some(&model_stage),
                Some(&worker_type),
                async_chunk,
                processor,
            )?
        };
        if (engine_source || engine_target)
            && has_downstream_stages != Some(worker.is_some() || engine_source)
        {
            return Err(PyValueError::new_err(format!(
                "Invalid rust_full downstream flag for stage {stage}"
            )));
        }
        Ok(Self {
            stage,
            model_stage,
            worker_type,
            async_chunk,
            worker,
            engine_source,
            engine_target,
            projection: None,
        })
    }

    #[staticmethod]
    fn projected_role(graph: &Bound<'_, PyList>, stage: u32) -> PyResult<&'static str> {
        Ok(Projection::resolve(graph, stage)?.role())
    }

    /// Physical edges only, after the same typed validation as each worker.
    #[staticmethod]
    fn physical_edges(graph: &Bound<'_, PyList>) -> PyResult<Vec<(u32, u32, bool)>> {
        Ok(Projection::all(graph)?
            .into_iter()
            .filter_map(|stage| {
                let link = stage.outgoing?;
                link.edge
                    .worker()
                    .map(|_| (link.source, link.target, link.edge.mode.streaming()))
            })
            .collect())
    }

    fn topology<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.projection.as_ref().map(|p| p.report(py)).transpose()
    }

    #[getter]
    fn logical_inbound(&self) -> Option<(u32, u32)> {
        if let Some(p) = &self.projection {
            return p.incoming.map(|link| (link.source, link.target));
        }
        self.stage.checked_sub(1).map(|src| (src, self.stage))
    }

    #[getter]
    fn logical_outbound(&self) -> Option<(u32, u32)> {
        if let Some(p) = &self.projection {
            return p.outgoing.map(|link| (link.source, link.target));
        }
        (self.worker.is_some() || self.engine_source).then(|| (self.stage, self.stage + 1))
    }

    #[getter]
    pub(crate) fn inbound(&self) -> Option<(u32, u32)> {
        self.logical_inbound().filter(|_| !self.engine_target)
    }

    #[getter]
    pub(crate) fn outbound(&self) -> Option<(u32, u32)> {
        self.logical_outbound().filter(|_| !self.engine_source)
    }

    fn direct_shm_links<'py>(
        &self,
        py: Python<'py>,
        scope: &str,
        atomic: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        crate::provider::ordered::DirectShm::new(self, scope, atomic).report(py)
    }

    #[getter]
    fn needs_transport(&self) -> bool {
        self.inbound().is_some() || self.outbound().is_some()
    }

    /// A duplex language request remains on the engine across input appends.
    /// The codec producer starts on the following talker stage.
    #[getter]
    fn duplex_language(&self) -> bool {
        self.stage == 0
            && self.async_chunk
            && self.engine_source
            && self.projection.as_ref().is_some_and(|p| {
                p.node.session == "duplex"
                    && p.outgoing
                        .and_then(|link| link.edge.input())
                        .is_some_and(|input| {
                            std::ptr::eq(input, &MINI45) || std::ptr::eq(input, &MINI55)
                        })
            })
    }

    /// A pure text prompt edge has no worker pumps or transport even
    /// when tensor-parallel workers produce its engine output.
    #[getter]
    fn prompt_handoff(&self) -> Option<&'static str> {
        let p = self.projection.as_ref()?;
        let link = p.incoming.or(p.outgoing)?;
        let input = link.edge.input()?;
        (link.source == 0
            && link.target == 1
            && !self.needs_transport()
            && std::ptr::eq(input, &MING_FLASH_INPUT))
        .then_some(input.path)
    }

    /// These sources expose complete sampled tokens or language-model rows
    /// on the output rank. Require both ends of the resolved graph, including
    /// MiniCPM's session mode, before suppressing any other rank's host copy.
    #[getter]
    fn source_tp(&self) -> Option<usize> {
        let p = self.projection.as_ref()?;
        let link = p.outgoing?;
        if link.source != 0 || link.target != 1 || p.incoming.is_some() || !p.node.multimodal {
            return None;
        }
        match (
            p.node.session.as_str(),
            self.async_chunk,
            link.edge.worker(),
        ) {
            ("turn", true, Some(builder)) if matches!(builder.path, STEP_STREAM | MING3_STREAM) => {
                Some(2)
            }
            ("turn", false, None) if std::ptr::eq(link.edge.input()?, &STEP_INPUT) => Some(2),
            ("duplex", true, None) => {
                let input = link.edge.input()?;
                if std::ptr::eq(input, &MINI45) {
                    Some(4)
                } else if std::ptr::eq(input, &MINI55) {
                    Some(2)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// H3 assembles complete conditioning only on the component leader.
    #[getter]
    fn worker_to_diffusion(&self) -> bool {
        self.inbound().is_none()
            && !self.async_chunk
            && self
                .worker
                .and_then(|builder| builder.input)
                .is_some_and(|input| std::ptr::eq(input, &H3_ENCODER))
    }

    #[getter]
    fn prewarm(&self) -> Option<&'static str> {
        let incoming = self.projection.as_ref()?.incoming?;
        (incoming.edge.from == MINI_TTS && incoming.edge.to == CODE2WAV).then_some(minicpm::PREWARM)
    }

    #[getter]
    fn processor(&self) -> Option<&'static str> {
        self.worker.map(|worker| worker.path)
    }

    #[pyo3(signature = (model, extra, source=None))]
    fn validate_options(
        &self,
        model: &Bound<'_, PyAny>,
        extra: &Bound<'_, PyDict>,
        source: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        if self.processor() == Some(nemotron::TALKER) {
            nemotron::validate(model, extra, source)?;
        }
        Ok(())
    }

    fn owners(&self) -> HashMap<&'static str, &'static str> {
        let send = if self.outbound().is_some() {
            "rust"
        } else {
            "none"
        };
        let recv = if self.inbound().is_some() {
            "rust"
        } else {
            "none"
        };
        HashMap::from([
            (
                "snapshot",
                if self.worker_type == "ar" && self.logical_outbound().is_some() {
                    "rust"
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
            (
                "output",
                if self.needs_transport() {
                    "rust"
                } else {
                    "none"
                },
            ),
        ])
    }
}

#[pyfunction]
#[pyo3(signature=(routes,sources,inputs,*,requires_multimodal_data=None))]
pub(super) fn check_topology(
    routes: Vec<Py<StageRoute>>,
    sources: Vec<Vec<u32>>,
    inputs: Vec<Option<String>>,
    requires_multimodal_data: Option<Vec<bool>>,
) -> PyResult<()> {
    if routes.len() < 2
        || sources.len() != routes.len()
        || inputs.len() != routes.len()
        || requires_multimodal_data
            .as_ref()
            .is_some_and(|v| v.len() != routes.len())
    {
        return Err(PyValueError::new_err(
            "rust_full requires complete multi-stage topology",
        ));
    }
    // Code2Wav receives its complete codec data from the Talker worker.
    // Both projected and distributed deployments declare a token-only request.
    if let Some(media) = &requires_multimodal_data {
        if routes
            .windows(2)
            .enumerate()
            .any(|(i, pair)| pair[0].get().processor() == Some(QWEN3_CODEC_FULL) && media[i + 1])
        {
            return Err(PyValueError::new_err(
                "rust_full Code2Wav default input cannot require prompt media",
            ));
        }
    }
    if routes.iter().any(|route| route.get().projection.is_some()) {
        return graph::check(
            &routes,
            &sources,
            &inputs,
            requires_multimodal_data.as_deref(),
        );
    }
    for (index, item) in routes.iter().enumerate() {
        let stage = item.get();
        let expected_source = stage.logical_inbound().map(|(source, _)| source);
        if stage.stage as usize != index
            || sources[index].iter().copied().ne(expected_source)
            || (index + 1 < routes.len()) != stage.logical_outbound().is_some()
        {
            return Err(PyValueError::new_err(format!(
                "rust_full requires consecutive single-source edges at stage {index}"
            )));
        }
        let input = inputs[index].as_deref();
        if (index == 0 && input.is_some())
            || (index > 0 && !routes[index - 1].get().matches_next(stage, input))
            || (stage.engine_target && requires_multimodal_data.as_ref().is_some_and(|v| v[index]))
        {
            return Err(PyValueError::new_err(format!(
                "rust_full incompatible incoming processor, mode or role at stage {index}"
            )));
        }
    }
    Ok(())
}
