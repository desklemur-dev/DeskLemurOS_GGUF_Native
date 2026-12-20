// SPDX-License-Identifier: MIT
// Copyright (c) 2026 desklemur-dev

//! Dense HF decoder layouts. Validate the complete inventory before writing any data.
//! Shapes here are in HF order; the GGUF writer reverses dimensions once.
use crate::{source::Tensor, Value};
use anyhow::{bail, ensure, Context, Result};

use serde_json::Value as Json;
use std::collections::BTreeMap;

pub enum Transform {
    Identity,
    NegExp,
    Scale(f32),
    ScaleRows(Vec<(usize, f32)>),
    SelectRows(Vec<usize>),
    StateLog(Vec<usize>),
    Columns(Vec<usize>),
    ReshapeF32(Vec<usize>),
    F32,
    Transpose,
    Rows(Vec<usize>),
    Add(f32),
    Stack(Vec<String>),
    ExpertHalf(usize),
    SliceRows(usize, usize),
    ExpertRows {
        experts: usize,
        transpose: bool,
    },
    Mla {
        heads: usize,
        nope: usize,
        value: usize,
        key: bool,
    },
    Squeeze,
}

type Model = (&'static str, &'static str, &'static str);
const DENSE: &[Model] = &[
    ("LlamaForCausalLM", "llama", "llama"),
    ("LLaMAForCausalLM", "llama", "llama"),
    ("MistralForCausalLM", "mistral", "llama"),
    ("Qwen2ForCausalLM", "qwen2", "qwen2"),
    ("Qwen3ForCausalLM", "qwen3", "qwen3"),
    ("GraniteForCausalLM", "granite", "granite"),
    ("SmolLM3ForCausalLM", "smollm3", "smollm3"),
    ("MaincoderForCausalLM", "maincoder", "maincoder"),
    ("Ernie4_5ForCausalLM", "ernie4_5", "ernie4_5"),
    ("Ernie4_5_ForCausalLM", "ernie4_5", "ernie4_5"),
    ("ArceeForCausalLM", "arcee", "arcee"),
    ("OlmoForCausalLM", "olmo", "olmo"),
    ("OLMoForCausalLM", "olmo", "olmo"),
    ("Olmo2ForCausalLM", "olmo2", "olmo2"),
    ("Olmo3ForCausalLM", "olmo3", "olmo2"),
    ("SeedOssForCausalLM", "seed_oss", "seed_oss"),
    ("OrionForCausalLM", "orion", "orion"),
    ("NemotronForCausalLM", "nemotron", "nemotron"),
    ("CohereForCausalLM", "cohere", "command-r"),
    ("XverseForCausalLM", "xverse", "xverse"),
    ("NanbeigeForCausalLM", "nanbeige", "nanbeige"),
    ("MiniCPMForCausalLM", "minicpm", "minicpm"),
    ("ApertusForCausalLM", "apertus", "apertus"),
    ("DeciLMForCausalLM", "deci", "deci"),
    (
        "PanguEmbeddedForCausalLM",
        "pangu_embedded",
        "pangu-embedded",
    ),
    ("GraniteSWAForCausalLM", "granite_swa", "granite_swa"),
    ("Glm4ForCausalLM", "glm4", "glm4"),
    (
        "HunYuanDenseV1ForCausalLM",
        "hunyuan_v1_dense",
        "hunyuan-dense",
    ),
    ("Cohere2ForCausalLM", "cohere2", "cohere2"),
];

pub fn registry() -> impl Iterator<Item = Model> {
    DENSE
        .iter()
        .chain(crate::classic::MODELS)
        .chain(crate::experts::MODELS)
        .chain(crate::gemmas::MODELS)
        .chain(crate::decoders::MODELS)
        .chain(crate::latent::MODELS)
        .chain(crate::hybrid::MODELS)
        .chain(crate::liquid::MODELS)
        .chain(crate::deepseek::MODELS)
        .chain(crate::more_moe::MODELS)
        .chain(crate::plamo::MODELS)
        .chain(crate::pinned_dense::MODELS)
        .chain(crate::pinned_recurrent::MODELS)
        .chain(crate::pinned_extra::MODELS)
        .chain(crate::ssm::MODELS)
        .copied()
}

pub fn plan(config: &Json, tensors: &BTreeMap<String, Tensor>) -> Result<Plan> {
    let kind = config["model_type"]
        .as_str()
        .context("Missing model_type")?;
    let class = match &config["architectures"] {
        Json::Null => None,
        Json::Array(names) if names.len() == 1 => {
            Some(names[0].as_str().context("Expected an architecture name")?)
        }
        _ => bail!("Expected one architecture"),
    };
    let id = registry()
        .find(|&(name, ty, _)| kind == ty && class.is_none_or(|v| v == name))
        .with_context(|| format!("Unsupported architecture {class:?} for {kind}"))?;
    // A reference to the declared decoder is metadata only. Resolve no imports
    // and reject an unknown or ambiguous override even on a familiar model type.
    if let Some(map) = config.get("auto_map").filter(|v| !v.is_null()) {
        ensure!(
            class.is_some()
                && map["AutoModelForCausalLM"]
                    .as_str()
                    .and_then(|v| v.rsplit_once('.'))
                    .is_some_and(|(_, name)| Some(name) == id.0.rsplit('.').next()),
            "Unsupported custom model code"
        );
    }
    if class.is_none() {
        ensure!(
            !registry().any(|(_, ty, arch)| ty == kind && arch != id.2),
            "Ambiguous model_type, specify the exact decoder class"
        );
    }
    for key in [
        "quantization_config",
        "quantization",
        "compression_config",
        "vision_config",
        "audio_config",
        "video_config",
        "llm_config",
        "vision_tower",
        "mm_vision_tower",
        "custom_pipelines",
        "text_config",
        "draft_vocab_size",
    ] {
        ensure!(config[key].is_null(), "Unsupported {} variant: {key}", id.0);
    }
    ensure!(
        config["is_causal"] != false && config["is_encoder_decoder"] != true,
        "Expected a causal decoder"
    );
    let params = if config["rope_parameters"].is_null() {
        &config["rope_scaling"]
    } else {
        &config["rope_parameters"]
    };
    if matches!(
        id.2,
        "minicpm" | "minicpm3" | "phi3" | "phimoe" | "pangu-embedded" | "apertus"
    ) && ["type", "rope_type"]
        .iter()
        .any(|k| matches!(params[*k].as_str(), Some("longrope" | "su")))
    {
        return crate::latent::longrope(config, tensors, params);
    }
    let result = if crate::classic::MODELS.contains(&id) {
        crate::classic::plan(config, tensors)
    } else if crate::experts::MODELS.contains(&id) {
        crate::experts::plan(config, tensors)
    } else if crate::decoders::MODELS.contains(&id) {
        crate::decoders::plan(config, tensors)
    } else if crate::latent::MODELS.contains(&id) {
        crate::latent::plan(config, tensors)
    } else if crate::hybrid::MODELS.contains(&id) {
        crate::hybrid::plan(config, tensors)
    } else if crate::liquid::MODELS.contains(&id) {
        crate::liquid::plan(config, tensors)
    } else if crate::deepseek::MODELS.contains(&id) {
        crate::deepseek::plan(config, tensors)
    } else if crate::more_moe::MODELS.contains(&id) {
        crate::more_moe::plan(config, tensors)
    } else if crate::plamo::MODELS.contains(&id) {
        crate::plamo::plan(config, tensors)
    } else if crate::pinned_dense::MODELS.contains(&id) {
        crate::pinned_dense::plan(config, tensors)
    } else if crate::pinned_recurrent::MODELS.contains(&id) {
        crate::pinned_recurrent::plan(config, tensors)
    } else if crate::pinned_extra::MODELS.contains(&id) {
        crate::pinned_extra::plan(config, tensors)
    } else if crate::ssm::MODELS.contains(&id) {
        crate::ssm::plan(config, tensors)
    } else if crate::gemmas::MODELS.contains(&id) {
        crate::gemmas::plan(config, tensors)
    } else {
        dense(config, tensors, id.2)
    }?;
    ensure!(
        result.arch == id.2,
        "Planner and registry disagree on architecture"
    );
    Ok(result)
}

pub struct Weight {
    pub transform: Transform,
    pub src: String,
    pub dst: String,
    // HF split halves -> adjacent rotary pairs, independently for each head.
    pub permute_heads: Option<usize>,
}

pub struct Plan {
    pub arch: String,
    pub metadata: BTreeMap<String, Value>,
    pub tensors: Vec<Weight>,
    pub vocab: usize,
    pub longrope: Option<[Vec<f32>; 2]>,
    pub rope_freqs: Option<Vec<f32>>,
}

#[derive(serde::Deserialize)]
struct Config {
    model_type: String,
    vocab_size: u32,
    max_position_embeddings: u32,
    hidden_size: u32,
    intermediate_size: u32,
    num_hidden_layers: u32,
    num_attention_heads: u32,
    num_key_value_heads: Option<u32>,
    head_dim: Option<u32>,
    rms_norm_eps: f32,
    hidden_act: Option<String>,
    attention_bias: Option<bool>,
    #[serde(default)]
    mlp_bias: bool,
    #[serde(default)]
    tie_word_embeddings: bool,
    use_sliding_window: Option<bool>,
    sliding_window: Option<u32>,
    layer_types: Option<Vec<String>>,
}

impl Config {
    fn read(raw: &Json, arch: &str) -> Result<Self> {
        let norm_key = match arch {
            "nemotron" | "command-r" | "cohere2" => [
                "layer_norm_eps",
                "layer_norm_epsilon",
                "norm_epsilon",
                "norm_eps",
            ]
            .into_iter()
            .find(|k| !raw[*k].is_null())
            .unwrap_or("layer_norm_eps"),
            _ => "rms_norm_eps",
        };
        let mut values = raw.clone();
        if arch == "olmo" {
            values["rms_norm_eps"] = Json::from(1e-5);
        } else if norm_key != "rms_norm_eps" {
            values["rms_norm_eps"] = raw[norm_key].clone();
        }
        if matches!(arch, "command-r" | "cohere2") && values["tie_word_embeddings"].is_null() {
            values["tie_word_embeddings"] = Json::Bool(true);
        }
        if arch == "granite_swa" && values["sliding_window"].is_null() {
            values["sliding_window"] = Json::from(128);
        }
        if arch == "deci" {
            ensure!(
                raw["block_configs"].is_null(),
                "Heterogeneous Deci block_configs are unsupported"
            );
        }
        let c: Self = serde_json::from_value(values).context("Invalid decoder config.json")?;
        ensure!(
            (raw["num_experts"].is_null() || (arch == "hunyuan-dense" && raw["num_experts"] == 1))
                && raw["num_local_experts"].is_null(),
            "Unexpected expert configuration"
        );
        let valid_act = match arch {
            "apertus" => matches!(c.hidden_act.as_deref(), None | Some("xielu")),
            "arcee" | "nemotron" => matches!(
                c.hidden_act.as_deref(),
                None | Some("relu2" | "squared-relu" | "relu_squared")
            ),
            _ => matches!(c.hidden_act.as_deref(), None | Some("silu" | "swish")),
        };
        ensure!(valid_act, "Unsupported activation for {arch}");
        ensure!(
            !c.mlp_bias || matches!(arch, "llama" | "granite" | "granite_swa" | "nemotron"),
            "Unsupported MLP bias for {arch}"
        );
        ensure!(
            c.attention_bias != Some(true)
                || matches!(
                    arch,
                    "glm4"
                        | "apertus"
                        | "pangu-embedded"
                        | "llama"
                        | "qwen2"
                        | "granite_swa"
                        | "granite"
                        | "seed_oss"
                        | "ernie4_5"
                        | "nemotron"
                ),
            "Unsupported attention bias for {arch}"
        );
        if arch == "smollm3" {
            ensure!(
                raw["no_rope_layer_interval"].is_null() || raw["no_rope_layer_interval"] == 4,
                "Unsupported NoPE interval"
            );
            if let Some(layers) = raw["no_rope_layers"].as_array() {
                ensure!(
                    layers.len() == c.num_hidden_layers as usize
                        && layers
                            .iter()
                            .enumerate()
                            .all(|(i, x)| x.as_u64() == Some(u64::from((i + 1) % 4 != 0))),
                    "Unsupported NoPE pattern"
                );
            }
        }
        if matches!(arch, "command-r" | "cohere2") {
            ensure!(c.tie_word_embeddings, "Cohere requires tied embeddings");
        }
        if matches!(arch, "olmo2" | "nemotron" | "orion" | "xverse" | "apertus") {
            ensure!(!c.tie_word_embeddings, "{arch} requires an output weight");
        }
        Ok(c)
    }

    fn window(&self, raw: &Json, arch: &str, meta: &mut BTreeMap<String, Value>) -> Result<()> {
        let supported = matches!(arch, "cohere2" | "olmo2" | "granite_swa");
        let enabled = self.use_sliding_window.unwrap_or(
            self.sliding_window.is_some()
                && self.model_type != "qwen2"
                && self.model_type != "qwen3",
        );
        let window = self.sliding_window.unwrap_or(0);
        let layers = self.num_hidden_layers as usize;
        if matches!(arch, "cohere2" | "granite_swa") {
            ensure!(enabled, "Missing sliding window for {arch}");
        }
        if let Some(types) = &self.layer_types {
            ensure!(
                types.len() == layers
                    && types.iter().all(|s| s == "full_attention"
                        || (enabled && supported && s == "sliding_attention")),
                "Unsupported layer_types for {arch}"
            );
        }
        if !enabled {
            return Ok(());
        }
        ensure!(window > 0, "Invalid attention window");
        if !supported {
            ensure!(
                window >= self.max_position_embeddings,
                "Unsupported sliding-window attention for {arch}"
            );
            return Ok(());
        }
        let pattern = if let Some(types) = &self.layer_types {
            types
                .iter()
                .map(|s| s == "sliding_attention")
                .collect::<Vec<_>>()
        } else if let Some(spec) = raw["sliding_window_pattern"].as_str() {
            ensure!(
                !spec.is_empty() && spec.bytes().all(|b| b == b'L' || b == b'G'),
                "Invalid sliding pattern"
            );
            spec.bytes()
                .cycle()
                .take(layers)
                .map(|b| b == b'L')
                .collect()
        } else {
            let step =
                serde_json::from_value::<Option<usize>>(raw["sliding_window_pattern"].clone())?
                    .unwrap_or(4);
            ensure!(step > 0, "Invalid sliding window period");
            (0..layers)
                .map(|i| {
                    if arch == "granite_swa" {
                        i % step != 0
                    } else {
                        (i + 1) % step != 0
                    }
                })
                .collect()
        };
        meta.insert(
            format!("{arch}.attention.sliding_window"),
            Value::U32(window),
        );
        meta.insert(
            format!("{arch}.attention.sliding_window_pattern"),
            Value::Bools(pattern),
        );
        Ok(())
    }
}

fn dense(config: &Json, tensors: &BTreeMap<String, Tensor>, arch: &str) -> Result<Plan> {
    let c = Config::read(config, arch)?;
    // Normalize the original ERNIE namespace for planning only. Packed
    // projections become byte ranges during writing, never cloned matrices.
    let mut ranges = BTreeMap::new();
    let mut virtual_inputs = BTreeMap::new();
    let heads = c.num_attention_heads;
    let kv = c.num_key_value_heads.unwrap_or(heads);
    ensure!(
        heads > 0 && kv > 0 && heads % kv == 0,
        "Invalid attention head counts: {heads} / {kv}"
    );
    ensure!(
        c.head_dim.is_some() || c.hidden_size % heads == 0,
        "hidden_size must divide evenly into heads"
    );
    let dim = c.head_dim.unwrap_or(c.hidden_size / heads);
    ensure!(
        dim > 0 && dim % 2 == 0,
        "Invalid rotary head dimension {dim}"
    );
    let q = heads.checked_mul(dim).context("Attention size overflow")?;
    let k = kv * dim;
    ensure!(
        !matches!(
            arch,
            "qwen2" | "olmo" | "olmo2" | "cohere2" | "command-r" | "nemotron" | "orion" | "granite"
        ) || q == c.hidden_size,
        "{arch} query width must match hidden_size"
    );
    ensure!(
        (1..=512).contains(&c.num_hidden_layers),
        "Layer count exceeds llama.cpp limits"
    );
    ensure!(
        c.rms_norm_eps.is_finite() && c.rms_norm_eps > 0.,
        "Invalid rms_norm_eps"
    );
    let mut metadata = BTreeMap::from([(
        "general.architecture".to_owned(),
        Value::Str(arch.to_owned()),
    )]);
    for (key, n) in [
        ("vocab_size", c.vocab_size),
        ("context_length", c.max_position_embeddings),
        ("embedding_length", c.hidden_size),
        ("feed_forward_length", c.intermediate_size),
        ("block_count", c.num_hidden_layers),
        ("attention.head_count", heads),
        ("attention.head_count_kv", kv),
        ("attention.key_length", dim),
        ("attention.value_length", dim),
        ("rope.dimension_count", dim),
    ] {
        ensure!(n > 0, "Invalid {key}");
        metadata.insert(format!("{arch}.{key}"), Value::U32(n));
    }
    let eps = if matches!(
        arch,
        "olmo" | "command-r" | "cohere2" | "nemotron" | "orion"
    ) {
        "layer_norm_epsilon"
    } else {
        "layer_norm_rms_epsilon"
    };
    metadata.insert(
        format!("{arch}.attention.{eps}"),
        Value::F32(c.rms_norm_eps),
    );
    c.window(config, arch, &mut metadata)?;
    let mut put_scale = |field: &str, key: &str, default: Option<f32>| -> Result<()> {
        let val = serde_json::from_value::<Option<f32>>(config[field].clone())?.or(default);
        if let Some(n) = val {
            ensure!(n.is_finite() && n > 0., "Invalid {field}");
            metadata.insert(format!("{arch}.{key}"), Value::F32(n));
        }
        Ok(())
    };
    match arch {
        "granite" | "granite_swa" => {
            put_scale("attention_multiplier", "attention.scale", Some(1.))?;
            put_scale("embedding_multiplier", "embedding_scale", Some(1.))?;
            put_scale("residual_multiplier", "residual_scale", Some(1.))?;
            put_scale("logits_scaling", "logit_scale", Some(1.))?;
        }
        "command-r" | "cohere2" => put_scale("logit_scale", "logit_scale", Some(0.0625))?,
        "olmo" => put_scale("clip_qkv", "attention.clamp_kqv", None)?,
        _ => (),
    }
    if arch == "minicpm" {
        for (key, field, kind) in [
            ("embedding_scale", "scale_emb", 0),
            ("residual_scale", "scale_depth", 1),
            ("logit_scale", "dim_model_base", 2),
        ] {
            let x = config[field]
                .as_f64()
                .with_context(|| format!("Missing {field}"))?;
            let v = match kind {
                1 => x / f64::from(c.num_hidden_layers).sqrt(),
                2 => f64::from(c.hidden_size) / x,
                _ => x,
            } as f32;
            ensure!(v.is_finite() && v > 0., "Invalid {field}");
            metadata.insert(format!("{arch}.{key}"), Value::F32(v));
        }
    }
    if arch == "nanbeige" {
        let loops =
            serde_json::from_value::<Option<u32>>(config["num_loops"].clone())?.unwrap_or(1);
        ensure!((1..=512).contains(&loops), "Invalid loop count");
        metadata.insert(format!("{arch}.num_loops"), Value::U32(loops));
        metadata.insert(
            format!("{arch}.skip_loop_final_norm"),
            Value::Bool(
                serde_json::from_value::<Option<bool>>(config["skip_loop_final_norm"].clone())?
                    .unwrap_or(false),
            ),
        );
    }
    if arch == "granite_swa" && !config["no_rope_layers"].is_null() {
        let pattern = config["no_rope_layers"]
            .as_array()
            .context("Expected array of RoPE flags")?;
        ensure!(
            pattern.len() == c.num_hidden_layers as usize,
            "Wrong RoPE layer count"
        );
        let bits = pattern
            .iter()
            .map(|x| match x.as_u64() {
                Some(0) => Ok(false),
                Some(1) => Ok(true),
                _ => x.as_bool().context("Invalid RoPE flag"),
            })
            .collect::<Result<Vec<_>>>()?;
        metadata.insert(format!("{arch}.attention.rope_pattern"), Value::Bools(bits));
    }
    let mut per_layer = vec![kv; c.num_hidden_layers as usize];
    if arch == "deci" && !config["num_key_value_heads_per_layer"].is_null() {
        per_layer = serde_json::from_value(config["num_key_value_heads_per_layer"].clone())?;
        ensure!(
            per_layer.len() == c.num_hidden_layers as usize
                && per_layer.iter().all(|&n| n > 0 && heads.is_multiple_of(n)),
            "Invalid per-layer KV heads"
        );
        metadata.insert(
            format!("{arch}.attention.head_count_kv"),
            Value::U32s(per_layer.clone()),
        );
    }
    let rope_freqs = rotary(config, arch, dim, &mut metadata)?;
    let rot = match metadata.get(&format!("{arch}.rope.dimension_count")) {
        Some(Value::U32(n)) => *n as usize,
        _ => unreachable!(),
    };
    let (h, ff, vocab) = (
        c.hidden_size as usize,
        c.intermediate_size as usize,
        c.vocab_size as usize,
    );
    let (q, k, dim) = (q as usize, k as usize, dim as usize);
    let ernie_original = tensors;
    let tensors = if arch == "ernie4_5" {
        for (name, t) in tensors {
            let key = name
                .strip_prefix("ernie.")
                .map_or_else(|| name.clone(), |s| format!("model.{s}"));
            let mut part = |target: String, offset: usize, len: usize| -> Result<()> {
                let mut slice = t.clone();
                slice.shape[0] = len;
                ensure!(
                    virtual_inputs.insert(target.clone(), slice).is_none(),
                    "Conflicting ERNIE projections"
                );
                ranges.insert(target, (name.clone(), offset, len));
                Ok(())
            };
            if let Some(base) = key.strip_suffix("self_attn.qkv_proj.weight") {
                ensure!(t.shape == [q + 2 * k, h], "Invalid packed QKV");
                for (dest, start, count) in [("q", 0, q), ("k", q, k), ("v", q + k, k)] {
                    part(format!("{base}self_attn.{dest}_proj.weight"), start, count)?;
                }
            } else if let Some(base) = key.strip_suffix("mlp.up_gate_proj.weight") {
                ensure!(t.shape == [2 * ff, h], "Invalid packed MLP");
                part(format!("{base}mlp.gate_proj.weight"), 0, ff)?;
                part(format!("{base}mlp.up_proj.weight"), ff, ff)?;
            } else {
                ensure!(
                    virtual_inputs.insert(key, t.clone()).is_none(),
                    "Duplicate ERNIE tensor"
                );
            }
        }
        &virtual_inputs
    } else {
        tensors
    };
    let mut pending: BTreeMap<_, _> = tensors.iter().map(|(key, t)| (key.as_str(), t)).collect();
    let mut weights = Vec::with_capacity(tensors.len());
    if arch == "apertus" {
        use std::io::{Read, Seek, SeekFrom};
        for param in ["alpha_n", "alpha_p", "beta", "eps"] {
            let mut values = Vec::new();
            for i in 0..c.num_hidden_layers {
                let key = format!("model.layers.{i}.mlp.act_fn.{param}");
                let t = pending
                    .remove(key.as_str())
                    .with_context(|| format!("Missing {key}"))?;
                ensure!(t.shape.iter().all(|&n| n == 1), "Expected scalar {key}");
                let mut f = std::fs::File::open(&t.path)?;
                f.seek(SeekFrom::Start(t.offset))?;
                let mut buf = [0u8; 4];
                let data = &mut buf[..t.dtype.size()];
                f.read_exact(data)?;
                let value = crate::writer::decode(data, t.dtype);
                ensure!(value.is_finite(), "Invalid {key}");
                values.push(value);
            }
            metadata.insert(format!("xielu.{param}"), Value::Floats(values));
        }
    }
    // Older HF releases serialize this derived buffer per layer or per model.
    let mut derived = |src: &str| -> Result<()> {
        if let Some(t) = pending.remove(src) {
            ensure!(
                t.shape == [rot / 2],
                "Unexpected rotary frequency shape for {src}"
            );
        }
        Ok(())
    };
    derived("model.rotary_emb.inv_freq")?;
    for i in 0..c.num_hidden_layers {
        derived(&format!("model.layers.{i}.self_attn.rotary_emb.inv_freq"))?;
    }
    // PyTorch state dicts may contain two names for the same storage. GGUF
    // reuses token_embd for a tied output when output.weight is omitted.
    if c.tie_word_embeddings {
        if let Some(t) = pending.remove("lm_head.weight") {
            ensure!(t.shape == [vocab, h], "Invalid tied lm_head.weight shape");
        }
    }
    let mut add = |src: &str, dst: &str, shape: &[usize], permute_heads| -> Result<()> {
        let t = pending
            .remove(src)
            .with_context(|| format!("Missing tensor {src}"))?;
        ensure!(
            t.shape == shape,
            "{src}: expected shape {shape:?}, got {:?}",
            t.shape
        );
        weights.push(Weight {
            src: src.into(),
            dst: dst.into(),
            permute_heads,
            transform: if arch == "nemotron" && src.ends_with("norm.weight") {
                Transform::Add(1.)
            } else if shape.len() == 2 && dst.ends_with("_norm.weight") {
                Transform::F32
            } else {
                Transform::Identity
            },
        });
        Ok(())
    };
    add(
        "model.embed_tokens.weight",
        "token_embd.weight",
        &[vocab, h],
        None,
    )?;
    if arch != "olmo" {
        add("model.norm.weight", "output_norm.weight", &[h], None)?;
    }
    if matches!(arch, "nemotron" | "orion") {
        add("model.norm.bias", "output_norm.bias", &[h], None)?;
    }
    if !c.tie_word_embeddings {
        add("lm_head.weight", "output.weight", &[vocab, h], None)?;
    }
    if arch == "qwen2" && tensors.contains_key("lm_head.bias") {
        add("lm_head.bias", "output.bias", &[vocab], None)?;
    }

    let permute = matches!(
        arch,
        "llama"
            | "olmo"
            | "granite"
            | "arcee"
            | "smollm3"
            | "xverse"
            | "minicpm"
            | "nanbeige"
            | "deci"
    );
    let qkv_bias = c.attention_bias.unwrap_or(matches!(
        arch,
        "qwen2" | "seed_oss" | "glm4" | "pangu-embedded"
    ));
    for i in 0..c.num_hidden_layers {
        let kv = per_layer[i as usize];
        let k = kv as usize * dim;
        let mut layer = |src: &str, dst: &str, shape: &[usize], heads| {
            add(
                &format!("model.layers.{i}.{src}"),
                &format!("blk.{i}.{dst}"),
                shape,
                heads,
            )
        };
        if arch == "granite_swa" {
            let sinks = if tensors.contains_key(&format!("model.layers.{i}.self_attn.sinks")) {
                "self_attn.sinks"
            } else {
                "self_attn.sinks.weight"
            };
            layer(sinks, "attn_sinks.weight", &[heads as usize], None)?;
        }
        match arch {
            "glm4" => {
                layer("input_layernorm.weight", "attn_norm.weight", &[h], None)?;
                layer(
                    "post_self_attn_layernorm.weight",
                    "post_attention_norm.weight",
                    &[h],
                    None,
                )?;
                layer(
                    "post_attention_layernorm.weight",
                    "ffn_norm.weight",
                    &[h],
                    None,
                )?;
                layer(
                    "post_mlp_layernorm.weight",
                    "post_ffw_norm.weight",
                    &[h],
                    None,
                )?;
                layer(
                    "mlp.gate_up_proj.weight",
                    "ffn_up.weight",
                    &[2 * ff, h],
                    None,
                )?;
            }
            "olmo" => (),
            "olmo2" => {
                layer(
                    "post_attention_layernorm.weight",
                    "post_attention_norm.weight",
                    &[h],
                    None,
                )?;
                layer(
                    "post_feedforward_layernorm.weight",
                    "post_ffw_norm.weight",
                    &[h],
                    None,
                )?;
            }
            "command-r" | "cohere2" => {
                layer("input_layernorm.weight", "attn_norm.weight", &[h], None)?
            }
            _ => {
                layer("input_layernorm.weight", "attn_norm.weight", &[h], None)?;
                let post = if arch == "seed_oss" {
                    "post_attention_norm.weight"
                } else {
                    "ffn_norm.weight"
                };
                layer("post_attention_layernorm.weight", post, &[h], None)?;
                if matches!(arch, "nemotron" | "orion") {
                    layer("input_layernorm.bias", "attn_norm.bias", &[h], None)?;
                    layer("post_attention_layernorm.bias", "ffn_norm.bias", &[h], None)?;
                }
            }
        }
        match arch {
            "hunyuan-dense" => {
                layer(
                    "self_attn.query_layernorm.weight",
                    "attn_q_norm.weight",
                    &[dim],
                    None,
                )?;
                layer(
                    "self_attn.key_layernorm.weight",
                    "attn_k_norm.weight",
                    &[dim],
                    None,
                )?;
            }
            "apertus" | "qwen3" | "maincoder" | "olmo2" => {
                layer(
                    "self_attn.q_norm.weight",
                    "attn_q_norm.weight",
                    &[if arch == "olmo2" { q } else { dim }],
                    None,
                )?;
                layer(
                    "self_attn.k_norm.weight",
                    "attn_k_norm.weight",
                    &[if arch == "olmo2" { k } else { dim }],
                    None,
                )?;
            }
            "command-r" if c.num_hidden_layers >= 64 => {
                layer(
                    "self_attn.q_norm.weight",
                    "attn_q_norm.weight",
                    &[heads as usize, dim],
                    None,
                )?;
                layer(
                    "self_attn.k_norm.weight",
                    "attn_k_norm.weight",
                    &[kv as usize, dim],
                    None,
                )?;
            }
            _ => (),
        }
        for (src, dst, rows, cols, p, bias) in [
            (
                "self_attn.q_proj",
                "attn_q",
                q,
                h,
                permute.then_some(heads as usize),
                qkv_bias,
            ),
            (
                "self_attn.k_proj",
                "attn_k",
                k,
                h,
                permute.then_some(kv as usize),
                qkv_bias,
            ),
            ("self_attn.v_proj", "attn_v", k, h, None, qkv_bias),
            (
                "self_attn.o_proj",
                "attn_output",
                h,
                q,
                None,
                arch == "pangu-embedded"
                    || (matches!(
                        arch,
                        "llama" | "granite" | "granite_swa" | "apertus" | "nemotron" | "ernie4_5"
                    ) && qkv_bias),
            ),
            ("mlp.gate_proj", "ffn_gate", ff, h, None, c.mlp_bias),
            ("mlp.up_proj", "ffn_up", ff, h, None, c.mlp_bias),
            ("mlp.down_proj", "ffn_down", h, ff, None, c.mlp_bias),
        ] {
            if (src == "mlp.gate_proj" && matches!(arch, "arcee" | "nemotron" | "apertus"))
                || (arch == "glm4" && matches!(src, "mlp.up_proj" | "mlp.gate_proj"))
            {
                continue;
            }
            layer(
                &format!("{src}.weight"),
                &format!("{dst}.weight"),
                &[rows, cols],
                p,
            )?;
            if bias {
                layer(&format!("{src}.bias"), &format!("{dst}.bias"), &[rows], p)?;
            }
        }
    }
    if let Some(name) = pending.keys().next() {
        bail!("Unexpected {arch} tensor {name}. Check the model architecture and checkpoint");
    }
    if arch == "ernie4_5" {
        for weight in &mut weights {
            if let Some((src, start, len)) = ranges.remove(&weight.src) {
                weight.src = src;
                weight.transform = Transform::SliceRows(start, len);
            } else if let Some(base) = weight.src.strip_prefix("model.") {
                let original = format!("ernie.{base}");
                if ernie_original.contains_key(&original) {
                    weight.src = original;
                }
            }
        }
    }
    Ok(Plan {
        arch: arch.to_owned(),
        metadata,
        tensors: weights,
        vocab,
        rope_freqs,
        longrope: None,
    })
}

pub fn rotary(
    raw: &Json,
    arch: &str,
    dim: u32,
    metadata: &mut BTreeMap<String, Value>,
) -> Result<Option<Vec<f32>>> {
    let mut params = &raw["rope_parameters"];
    if params.is_null() {
        params = &raw["rope_scaling"];
    } else {
        ensure!(
            raw["rope_scaling"].is_null() || *params == raw["rope_scaling"],
            "Ambiguous RoPE configuration"
        );
    }
    ensure!(
        params.is_null() || params.is_object(),
        "Invalid RoPE configuration"
    );
    for key in [
        "full_attention",
        "sliding_attention",
        "mrope_section",
        "short_factor",
        "long_factor",
    ] {
        ensure!(params[key].is_null(), "Unsupported RoPE parameter {key}");
    }
    let partial = matches!(arch, "cohere2" | "nemotron" | "chatglm" | "glm4");
    if partial {
        let frac = [
            &params["partial_rotary_factor"],
            &raw["partial_rotary_factor"],
            &raw["rotary_pct"],
        ]
        .into_iter()
        .find(|x| !x.is_null())
        .map(|x| x.as_f64().context("Invalid rotary fraction"))
        .transpose()?
        .unwrap_or(if arch == "glm4" { 0.5 } else { 1. });
        let rot = (dim as f64 * frac) as u32;
        ensure!(
            frac <= 1. && rot > 0 && rot.is_multiple_of(2),
            "Invalid partial rotary dimension"
        );
        metadata.insert(format!("{arch}.rope.dimension_count"), Value::U32(rot));
    }
    for scope in [raw, params] {
        ensure!(
            partial
                || scope["partial_rotary_factor"].is_null()
                || scope["partial_rotary_factor"].as_f64() == Some(1.0),
            "Partial rotary embedding is unsupported"
        );
    }
    let number = |key: &str, default: Option<f32>| -> Result<f32> {
        let x = if params[key].is_null() {
            default
        } else {
            params[key].as_f64().map(|x| x as f32)
        };
        x.filter(|x| x.is_finite() && *x > 0.)
            .with_context(|| format!("Missing or invalid RoPE {key}"))
    };
    let rope_theta: Option<f32> = serde_json::from_value(raw["rope_theta"].clone())?;
    let theta = number("rope_theta", rope_theta.or(Some(10_000.)))?;
    if let Some(top_level) = rope_theta {
        ensure!(top_level == theta, "Conflicting rope_theta values");
    }
    let mut put = |suffix: &str, value| {
        metadata.insert(format!("{arch}.rope.{suffix}"), value);
    };
    put("freq_base", Value::F32(theta));

    let kind = match (&params["rope_type"], &params["type"]) {
        (Json::Null, Json::Null) => "default",
        (Json::String(k), Json::Null) | (Json::Null, Json::String(k)) => k.as_str(),
        (Json::String(k), Json::String(other)) if k == other => k.as_str(),
        _ => bail!("Invalid or conflicting RoPE types"),
    };
    let context = || {
        params["original_max_position_embeddings"]
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .filter(|n| *n > 0)
            .context("RoPE requires original_max_position_embeddings")
    };
    match kind {
        "dynamic" if arch == "hunyuan-dense" => {
            ensure!(dim > 2, "NTK scaling requires a larger head");
            let freq = theta * number("alpha", Some(50.))?.powf(dim as f32 / (dim - 2) as f32);
            ensure!(freq.is_finite(), "Invalid NTK base");
            put("freq_base", Value::F32(freq));
        }
        "default" | "none" => ensure!(
            number("factor", Some(1.))? == 1.,
            "Missing RoPE scaling type"
        ),
        "linear" | "yarn" => {
            put("scaling.type", Value::Str(kind.to_owned()));
            put("scaling.factor", Value::F32(number("factor", None)?));
            if kind == "yarn" {
                put("scaling.original_context_length", Value::U32(context()?));
                for (key, suffix) in [
                    ("extrapolation_factor", "scaling.yarn_ext_factor"),
                    ("attention_factor", "scaling.yarn_attn_factor"),
                    ("attn_factor", "scaling.yarn_attn_factor"),
                    ("beta_fast", "scaling.yarn_beta_fast"),
                    ("beta_slow", "scaling.yarn_beta_slow"),
                ] {
                    if !params[key].is_null() {
                        put(suffix, Value::F32(number(key, None)?));
                    }
                }
            }
        }
        "llama3"
            if matches!(
                arch,
                "llama" | "granite" | "arcee" | "apertus" | "nanbeige" | "deci" | "granite_swa"
            ) =>
        {
            // llama.cpp expects per-pair wavelength multipliers, not a uniform
            // scaling.factor. Blend inverse scales in the transition band.
            let factor = number("factor", None)? as f64;
            let low = number("low_freq_factor", None)? as f64;
            let high = number("high_freq_factor", None)? as f64;
            let original = context()? as f64;
            ensure!(
                high > low && factor >= 1. && dim <= 16384,
                "Invalid llama3 RoPE parameters"
            );
            let freqs = (0..dim)
                .step_by(2)
                .map(|i| {
                    let wavelength =
                        std::f64::consts::TAU * (theta as f64).powf(i as f64 / dim as f64);
                    let blend = ((original / wavelength - low) / (high - low)).clamp(0., 1.);
                    (1. / ((1. - blend) / factor + blend)) as f32
                })
                .collect();
            return Ok(Some(freqs));
        }
        other => bail!("Unsupported RoPE scaling {other:?} for {arch}"),
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::source::Dtype;
    use serde_json::json;

    fn tensor(shape: &[usize]) -> Tensor {
        Tensor {
            path: "weights.bin".into(),
            offset: 0,
            shape: shape.to_vec(),
            dtype: Dtype::F16,
        }
    }

    fn fixture(model: &str) -> (Json, BTreeMap<String, Tensor>) {
        let config = json!({
            "model_type":model, "hidden_size":8, "vocab_size":32, "num_hidden_layers":1,
            "max_position_embeddings":512, "num_attention_heads":2, "num_key_value_heads":1,
            "intermediate_size":24, "rms_norm_eps":1e-5, "tie_word_embeddings":true,
        });
        let mut tensors = BTreeMap::from([
            ("model.embed_tokens.weight".to_owned(), tensor(&[32, 8])),
            ("model.norm.weight".to_owned(), tensor(&[8])),
        ]);
        for (name, t) in [
            ("input_layernorm", tensor(&[8])),
            ("post_attention_layernorm", tensor(&[8])),
            ("self_attn.q_proj", tensor(&[8, 8])),
            ("self_attn.k_proj", tensor(&[4, 8])),
            ("self_attn.v_proj", tensor(&[4, 8])),
            ("self_attn.o_proj", tensor(&[8, 8])),
            ("mlp.down_proj", tensor(&[8, 24])),
            ("mlp.up_proj", tensor(&[24, 8])),
            ("mlp.gate_proj", tensor(&[24, 8])),
        ] {
            tensors.insert(format!("model.layers.0.{name}.weight"), t);
        }
        (config, tensors)
    }

    #[test]
    fn excluded_model_types_cannot_resolve_without_a_class() {
        for ty in ["exaone", "exaone4", "exaone_moe"] {
            assert!(!registry().any(|(_, model_type, _)| model_type == ty));
            let (config, tensors) = fixture(ty);
            assert!(
                matches!(plan(&config, &tensors), Err(e) if e.to_string().starts_with("Unsupported architecture"))
            );
        }
    }

    #[test]
    fn grouped_queries_permute_by_projection_head_count() {
        for name in ["llama", "mistral"] {
            let (mut config, mut tensors) = fixture(name);
            config["tie_word_embeddings"] = json!(false);
            assert!(plan(&config, &tensors).is_err());
            tensors.insert("lm_head.weight".into(), tensor(&[32, 8]));
            let p = plan(&config, &tensors).unwrap();
            assert_eq!(p.arch, "llama");
            let ops: Vec<_> = p
                .tensors
                .iter()
                .filter_map(|w| w.permute_heads.map(|n| (w.dst.as_str(), n)))
                .collect();
            assert_eq!(
                ops,
                [("blk.0.attn_q.weight", 2), ("blk.0.attn_k.weight", 1)]
            );
        }
    }

    #[test]
    fn qwen2_tied_output_and_bias_vectors() {
        let (mut config, mut tensors) = fixture("qwen2");
        config["sliding_window"] = json!(128);
        config["use_sliding_window"] = json!(false);
        for (proj, n) in [("q", 8), ("k", 4), ("v", 4)] {
            tensors.insert(
                format!("model.layers.0.self_attn.{proj}_proj.bias"),
                tensor(&[n]),
            );
        }
        let p = plan(&config, &tensors).unwrap();
        assert_eq!(p.tensors.len(), 14);
        assert!(p
            .tensors
            .iter()
            .all(|t| t.permute_heads.is_none() && t.dst != "output.weight"));
        tensors.insert("lm_head.weight".into(), tensor(&[32, 8]));
        assert_eq!(plan(&config, &tensors).unwrap().tensors.len(), 14);
        config["use_sliding_window"] = json!(true);
        assert!(plan(&config, &tensors).is_err());
    }

    #[test]
    fn qwen3_explicit_head_dim_and_qk_norms() {
        let (mut config, mut tensors) = fixture("qwen3");
        config["head_dim"] = json!(8);
        for (key, shape) in [
            ("q_proj", &[16, 8][..]),
            ("k_proj", &[8, 8]),
            ("v_proj", &[8, 8]),
            ("o_proj", &[8, 16]),
            ("q_norm", &[8]),
            ("k_norm", &[8]),
        ] {
            tensors.insert(
                format!("model.layers.0.self_attn.{key}.weight"),
                tensor(shape),
            );
        }
        let p = plan(&config, &tensors).unwrap();
        assert!(matches!(
            p.metadata["qwen3.attention.key_length"],
            Value::U32(8)
        ));
        assert!(p
            .tensors
            .iter()
            .any(|t| t.dst == "blk.0.attn_q_norm.weight"));
        tensors.remove("model.layers.0.self_attn.k_norm.weight");
        assert!(plan(&config, &tensors).is_err());
    }

    #[test]
    fn llama3_scaling_emits_pair_factors() {
        let (mut config, tensors) = fixture("llama");
        config["rope_scaling"] = json!({
            "rope_type":"llama3","factor":8.,"high_freq_factor":4.,"low_freq_factor":1.,
            "original_max_position_embeddings":128,
        });
        let p = plan(&config, &tensors).unwrap();
        assert_eq!(p.rope_freqs.unwrap(), [1., 8.]);
        assert!(!p.metadata.contains_key("llama.rope.scaling.factor"));
    }

    #[test]
    fn rejects_noncausal_or_incomplete_layouts() {
        let (config, mut tensors) = fixture("llama");
        for (key, value) in [
            ("architectures", json!(["LlamaForSequenceClassification"])),
            ("num_attention_heads", json!(0)),
            ("num_key_value_heads", json!(3)),
            ("quantization_config", json!({"quant_method":"gptq"})),
            ("rope_scaling", json!({"rope_type":"dynamic","factor":2.})),
        ] {
            let mut invalid = config.clone();
            invalid[key] = value;
            assert!(plan(&invalid, &tensors).is_err(), "{key}");
        }
        tensors.insert("adapter.weight".into(), tensor(&[8, 4]));
        assert!(plan(&config, &tensors).is_err());
        tensors.remove("adapter.weight");
        tensors.insert(
            "model.layers.0.self_attn.k_proj.weight".into(),
            tensor(&[8, 4]),
        );
        assert!(plan(&config, &tensors).is_err());
    }
    #[test]
    fn longrope_requires_both_vectors_and_the_exact_rotary_width() {
        let (mut cfg, t) = fixture("minicpm");
        cfg["scale_depth"] = json!(1.4);
        cfg["scale_emb"] = json!(12.);
        cfg["dim_model_base"] = json!(4);
        cfg["rope_scaling"] = json!({"type":"longrope","original_max_position_embeddings":128,"long_factor":[1.0,2.0],"short_factor":[1.0,1.0]});
        let p = plan(&cfg, &t).unwrap();
        assert!(matches!(
            p.metadata["minicpm.rope.scaling.factor"],
            Value::F32(4.0)
        ));
        assert_eq!(p.longrope.unwrap(), [vec![1., 2.], vec![1., 1.]]);
        for bad in [json!([1]), json!([1, -1]), json!(null)] {
            cfg["rope_scaling"]["long_factor"] = bad;
            assert!(plan(&cfg, &t).is_err());
        }
    }

    #[test]
    fn hf_code_declarations_are_data_only_and_need_a_matching_class() {
        let (mut cfg, t) = fixture("nanbeige");
        cfg["architectures"] = json!(["NanbeigeForCausalLM"]);
        cfg["auto_map"] = json!({"AutoModelForCausalLM":"modeling.NanbeigeForCausalLM"});
        assert!(plan(&cfg, &t).is_ok());
        cfg["auto_map"]["AutoModelForCausalLM"] = json!("modeling.Other");
        assert!(plan(&cfg, &t).is_err());
        cfg["auto_map"] = Json::Null;
        cfg["custom_pipelines"] = json!({});
        assert!(plan(&cfg, &t).is_err());
    }
    #[test]
    fn registry_and_dense_layouts_agree() {
        let mut classes = std::collections::BTreeSet::new();
        for (class, kind, arch) in registry() {
            assert!(classes.insert(class));
            if !DENSE.contains(&(class, kind, arch)) {
                continue;
            }
            let (mut cfg, mut tensors) = fixture(kind);
            cfg["architectures"] = json!([class]);
            cfg["layer_norm_eps"] = json!(1e-5);
            if matches!(arch, "nemotron" | "olmo2" | "orion" | "apertus" | "xverse") {
                cfg["tie_word_embeddings"] = json!(false);
                tensors.insert("lm_head.weight".into(), tensor(&[32, 8]));
            }
            if arch == "olmo" {
                tensors.remove("model.norm.weight");
            }
            if matches!(arch, "orion" | "nemotron") {
                tensors.insert("model.norm.bias".into(), tensor(&[8]));
                for field in ["input_layernorm", "post_attention_layernorm"] {
                    tensors.insert(format!("model.layers.0.{field}.bias"), tensor(&[8]));
                }
            }
            if matches!(arch, "nemotron" | "arcee" | "apertus") {
                tensors.remove("model.layers.0.mlp.gate_proj.weight");
            }
            if matches!(arch, "olmo" | "olmo2") {
                tensors.remove("model.layers.0.input_layernorm.weight");
            }
            if matches!(arch, "command-r" | "cohere2" | "olmo") {
                tensors.remove("model.layers.0.post_attention_layernorm.weight");
            }
            if matches!(kind, "cohere2" | "olmo3") {
                cfg["sliding_window"] = json!(128);
            }
            if arch == "olmo2" {
                tensors.insert(
                    "model.layers.0.post_feedforward_layernorm.weight".into(),
                    tensor(&[8]),
                );
            }
            if matches!(arch, "apertus" | "qwen3" | "maincoder" | "olmo2") {
                let qdim = if arch == "olmo2" { 8 } else { 4 };
                tensors.insert(
                    "model.layers.0.self_attn.q_norm.weight".into(),
                    tensor(&[qdim]),
                );
                tensors.insert(
                    "model.layers.0.self_attn.k_norm.weight".into(),
                    tensor(&[4]),
                );
            }
            if matches!(arch, "glm4" | "pangu-embedded" | "qwen2" | "seed_oss") {
                for (proj, rows) in [("q", 8), ("k", 4), ("v", 4)] {
                    tensors.insert(
                        format!("model.layers.0.self_attn.{proj}_proj.bias"),
                        tensor(&[rows]),
                    );
                }
            }
            let scalar_file =
                std::env::temp_dir().join(format!("desklemur-xielu-{}.test", std::process::id()));
            match arch {
                "apertus" => {
                    use std::io::Write;
                    let mut f = std::fs::File::create_new(&scalar_file).unwrap();
                    f.write_all(&[0, 60]).unwrap();
                    for param in ["alpha_n", "alpha_p", "beta", "eps"] {
                        let mut value = tensor(&[]);
                        value.path = scalar_file.clone();
                        tensors.insert(format!("model.layers.0.mlp.act_fn.{param}"), value);
                    }
                }
                "minicpm" => {
                    cfg["scale_depth"] = json!(1.4);
                    cfg["scale_emb"] = json!(12.);
                    cfg["dim_model_base"] = json!(4);
                }
                "glm4" => {
                    for key in ["post_self_attn_layernorm", "post_mlp_layernorm"] {
                        tensors.insert(format!("model.layers.0.{key}.weight"), tensor(&[8]));
                    }
                    tensors.remove("model.layers.0.mlp.up_proj.weight");
                    tensors.remove("model.layers.0.mlp.gate_proj.weight");
                    tensors.insert(
                        "model.layers.0.mlp.gate_up_proj.weight".into(),
                        tensor(&[48, 8]),
                    );
                }
                "pangu-embedded" => {
                    tensors.insert("model.layers.0.self_attn.o_proj.bias".into(), tensor(&[8]));
                }
                "hunyuan-dense" => {
                    for key in ["query_layernorm", "key_layernorm"] {
                        tensors.insert(
                            format!("model.layers.0.self_attn.{key}.weight"),
                            tensor(&[4]),
                        );
                    }
                }
                "granite_swa" => {
                    tensors.insert("model.layers.0.self_attn.sinks".into(), tensor(&[2]));
                }
                "deci" => {
                    cfg["num_key_value_heads_per_layer"] = json!([1]);
                }
                _ => (),
            }
            let p = plan(&cfg, &tensors).unwrap_or_else(|e| panic!("{class}: {e}"));
            assert_eq!(p.arch, arch);
            if arch == "apertus" {
                assert!(matches!(&p.metadata["xielu.alpha_n"], Value::Floats(v) if v == &[1.]));
                assert_eq!(p.tensors.len() + 4, tensors.len());
                std::fs::remove_file(scalar_file).unwrap();
            } else {
                assert_eq!(p.tensors.len(), tensors.len());
            }
            if kind == "nemotron" {
                assert_eq!(
                    p.tensors
                        .iter()
                        .filter(|w| matches!(w.transform, Transform::Add(1.)))
                        .count(),
                    3
                );
            }
            tensors.remove("model.embed_tokens.weight");
            assert!(plan(&cfg, &tensors).is_err());
        }
    }
}
