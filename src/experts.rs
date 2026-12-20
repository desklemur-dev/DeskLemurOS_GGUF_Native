// SPDX-License-Identifier: MIT
// Copyright (c) 2026 desklemur-dev

//! Mixture-of-experts decoders. Expert axes stay in routing-index order,
//! independent of shard boundaries or the dictionary's lexicographic order.
use crate::{
    model::{rotary, Plan, Transform, Weight},
    source::Tensor,
    Value,
};
use anyhow::{bail, ensure, Context, Result};
use serde_json::Value as Json;
use std::collections::BTreeMap;

pub const MODELS: &[(&str, &str, &str)] = &[
    ("MixtralForCausalLM", "mixtral", "llama"),
    ("Qwen2MoeForCausalLM", "qwen2_moe", "qwen2moe"),
    ("Qwen3MoeForCausalLM", "qwen3_moe", "qwen3moe"),
    ("OlmoeForCausalLM", "olmoe", "olmoe"),
    ("GraniteMoeForCausalLM", "granitemoe", "granitemoe"),
    (
        "GraniteMoeSharedForCausalLM",
        "granitemoeshared",
        "granitemoe",
    ),
    ("DeepseekForCausalLM", "deepseek", "deepseek"),
    ("ArcticForCausalLM", "arctic", "arctic"),
    ("Ernie4_5_MoeForCausalLM", "ernie4_5_moe", "ernie4_5-moe"),
    ("MellumForCausalLM", "mellum", "mellum"),
    ("Dots1ForCausalLM", "dots1", "dots1"),
    ("SmallThinkerForCausalLM", "smallthinker", "smallthinker"),
    ("BailingMoeForCausalLM", "bailing_moe", "bailingmoe"),
    ("BailingMoeV2ForCausalLM", "bailing_moe", "bailingmoe2"),
    ("Glm4MoeForCausalLM", "glm4_moe", "glm4moe"),
    ("HunYuanMoEV1ForCausalLM", "hunyuan_v1_moe", "hunyuan-moe"),
    ("PhiMoEForCausalLM", "phimoe", "phimoe"),
    ("GrokForCausalLM", "grok", "grok"),
    ("Grok1ForCausalLM", "grok", "grok"),
    ("MiniMaxM2ForCausalLM", "minimax_m2", "minimax-m2"),
    ("GroveMoeForCausalLM", "qwen3_moe", "grovemoe"),
    (
        "modeling_grove_moe.GroveMoeForCausalLM",
        "qwen3_moe",
        "grovemoe",
    ),
];

pub(crate) struct Inventory<'a> {
    pub(crate) pending: BTreeMap<&'a str, &'a Tensor>,
    pub(crate) weights: Vec<Weight>,
}

impl Inventory<'_> {
    pub(crate) fn check(&mut self, src: &str, shape: &[usize]) -> Result<()> {
        let t = self
            .pending
            .remove(src)
            .with_context(|| format!("Missing tensor {src}"))?;
        ensure!(
            t.shape == shape,
            "{src}: expected {shape:?}, got {:?}",
            t.shape
        );
        Ok(())
    }

    pub(crate) fn add(
        &mut self,
        src: &str,
        dst: &str,
        shape: &[usize],
        permute_heads: Option<usize>,
        transform: Transform,
    ) -> Result<()> {
        self.check(src, shape)?;
        self.weights.push(Weight {
            src: src.into(),
            dst: dst.into(),
            permute_heads,
            transform,
        });
        Ok(())
    }

    pub(crate) fn plain(&mut self, src: &str, dst: &str, shape: &[usize]) -> Result<()> {
        self.add(src, dst, shape, None, Transform::Identity)
    }

    // A fused checkpoint packs gate then up *within* each expert. Reading
    // the first half of the file as gates would instead mix expert indices.
    fn split(&mut self, src: &str, dst: &str, suffix: &str, shape: &[usize]) -> Result<()> {
        self.check(src, shape)?;
        for (half, name) in ["gate", "up"].iter().enumerate() {
            self.weights.push(Weight {
                src: src.into(),
                dst: format!("{dst}.ffn_{name}_{suffix}.weight"),
                permute_heads: None,
                transform: Transform::ExpertHalf(half),
            });
        }
        Ok(())
    }

    pub(crate) fn routed(
        &mut self,
        src: &str,
        dst: &str,
        n: usize,
        ff: usize,
        h: usize,
    ) -> Result<()> {
        let prefix = format!("{src}.experts");
        ensure!(n > 0 && n <= 1024, "Invalid expert count");
        let rows = ff.checked_mul(2).context("Expert size overflow")?;
        for (gate_up, down) in [
            (
                format!("{prefix}.gate_up_proj"),
                format!("{prefix}.down_proj"),
            ),
            (
                format!("{prefix}.gate_up_proj.weight"),
                format!("{prefix}.down_proj.weight"),
            ),
            (
                format!("{src}.input_linear.weight"),
                format!("{src}.output_linear.weight"),
            ),
        ] {
            if self.pending.contains_key(gate_up.as_str()) {
                self.split(&gate_up, dst, "exps", &[n, rows, h])?;
                return self.plain(&down, &format!("{dst}.ffn_down_exps.weight"), &[n, h, ff]);
            }
        }
        let legacy = self
            .pending
            .contains_key(format!("{prefix}.0.w1.weight").as_str());
        let short = self
            .pending
            .contains_key(format!("{prefix}.0.gate.weight").as_str());
        let stacked = self
            .pending
            .contains_key(format!("{prefix}.gate_proj.weight").as_str());
        for (projection, old, rows, cols) in [
            ("gate", "w1", ff, h),
            ("up", "w3", ff, h),
            ("down", "w2", h, ff),
        ] {
            let target = format!("{dst}.ffn_{projection}_exps.weight");
            if stacked {
                self.plain(
                    &format!("{prefix}.{projection}_proj.weight"),
                    &target,
                    &[n, rows, cols],
                )?;
                continue;
            }
            let stem = if short {
                projection.to_string()
            } else if legacy {
                old.to_owned()
            } else {
                format!("{projection}_proj")
            };
            let mut sources = Vec::with_capacity(n);
            for index in 0..n {
                let name = format!("{prefix}.{index}.{stem}.weight");
                self.check(&name, &[rows, cols])?;
                sources.push(name);
            }
            self.weights.push(Weight {
                src: sources[0].clone(),
                dst: target,
                permute_heads: None,
                transform: Transform::Stack(sources),
            });
        }
        Ok(())
    }

    pub(crate) fn mlp(
        &mut self,
        prefix: &str,
        dst: &str,
        suffix: &str,
        ff: usize,
        h: usize,
    ) -> Result<()> {
        for (projection, rows, cols) in [("gate", ff, h), ("up", ff, h), ("down", h, ff)] {
            self.plain(
                &format!("{prefix}.{projection}_proj.weight"),
                &format!("{dst}.ffn_{projection}{suffix}.weight"),
                &[rows, cols],
            )?;
        }
        Ok(())
    }
}

// Mellum uses the same head dimensions for both attention types, with a
// separate frequency base and a per-layer mask for local attention.
fn mellum_rotary(
    config: &Json,
    layers: usize,
    dim: u32,
    metadata: &mut BTreeMap<String, Value>,
) -> Result<()> {
    if !config["mlp_layer_types"].is_null() {
        let kinds = config["mlp_layer_types"]
            .as_array()
            .context("Invalid mlp_layer_types")?;
        ensure!(
            kinds.len() == layers && kinds.iter().all(|ty| ty == "sparse"),
            "Only fully sparse Mellum layers are supported"
        );
    }
    let mut sliding = Vec::new();
    if !config["layer_types"].is_null() {
        let kinds = config["layer_types"]
            .as_array()
            .context("Invalid layer_types")?;
        ensure!(kinds.len() == layers, "Missing Mellum layer types");
        for kind in kinds {
            ensure!(
                kind == "sliding_attention" || kind == "full_attention",
                "Unsupported attention pattern"
            );
            sliding.push(kind == "sliding_attention");
        }
    }
    if sliding.contains(&true) {
        let window = config["sliding_window"]
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .filter(|n| *n > 0)
            .context("Missing Mellum sliding_window")?;
        ensure!(
            config["use_sliding_window"] != false,
            "Conflicting Mellum window parameters"
        );
        metadata.insert("mellum.attention.sliding_window".into(), Value::U32(window));
        metadata.insert(
            "mellum.attention.sliding_window_pattern".into(),
            Value::Bools(sliding),
        );
    }
    let params = &config["rope_parameters"];
    if params["full_attention"].is_null()
        && params["sliding_attention"].is_null()
        && (!params.is_null()
            || !config["rope_scaling"].is_null()
            || !config["rope_theta"].is_null())
    {
        ensure!(
            rotary(config, "mellum", dim, metadata)?.is_none(),
            "Unsupported Mellum RoPE"
        );
        return Ok(());
    }
    ensure!(
        config["rope_scaling"].is_null() && config["rope_theta"].is_null(),
        "Ambiguous Mellum RoPE"
    );
    for (kind, key, default) in [
        ("full_attention", "freq_base", 500000.),
        ("sliding_attention", "freq_base_swa", 10000.),
    ] {
        let p = &params[kind];
        ensure!(
            p.is_null()
                || (p.is_object()
                    && (p["rope_type"].is_null() || p["rope_type"] == "default")
                    && (p["partial_rotary_factor"].is_null()
                        || p["partial_rotary_factor"].as_f64() == Some(1.))),
            "Unsupported Mellum RoPE configuration"
        );
        let base = if p.is_null() {
            default
        } else {
            p["rope_theta"].as_f64().context("Missing rope_theta")? as f32
        };
        ensure!(base.is_finite() && base > 0., "Invalid Mellum rope_theta");
        metadata.insert(format!("mellum.rope.{key}"), Value::F32(base));
    }
    Ok(())
}

fn smallthinker_sliding(
    c: &Json,
    layers: usize,
    metadata: &mut BTreeMap<String, Value>,
) -> Result<()> {
    let Some(pattern) = c["sliding_window_layout"].as_array() else {
        ensure!(
            c["sliding_window_layout"].is_null() && c["sliding_window"].is_null(),
            "Invalid SmallThinker SWA layout"
        );
        return Ok(());
    };
    ensure!(pattern.len() == layers, "Invalid SmallThinker SWA count");
    if pattern.iter().all(|e| e == 0) {
        return Ok(());
    }
    // The runtime uses a fixed 4096 token window starting with a global layer.
    ensure!(
        pattern
            .iter()
            .enumerate()
            .all(|(i, e)| e == u32::from(i % 4 != 0))
            && c["sliding_window_size"] == 4096,
        "Unsupported SmallThinker SWA pattern"
    );
    metadata.insert(
        "smallthinker.attention.sliding_window".into(),
        Value::U32(4096),
    );
    metadata.insert(
        "smallthinker.attention.sliding_window_pattern".into(),
        Value::U32(4),
    );
    Ok(())
}

fn expert_rope(
    c: &Json,
    arch: &str,
    dim: u32,
    metadata: &mut BTreeMap<String, Value>,
) -> Result<Option<Vec<f32>>> {
    if arch == "hunyuan-moe" && c["rope_scaling"]["type"] == "dynamic" {
        let alpha = c["rope_scaling"]["alpha"]
            .as_f64()
            .context("Missing dynamic RoPE alpha")?;
        let base = c["rope_theta"]
            .as_f64()
            .context("Missing dynamic RoPE base")?;
        ensure!(
            c["rope_parameters"].is_null() && dim > 2 && alpha > 0. && base > 0.,
            "Invalid dynamic RoPE parameters"
        );
        let theta = (base * alpha.powf(dim as f64 / (dim - 2) as f64)) as f32;
        ensure!(theta.is_finite() && theta > 0., "Invalid dynamic RoPE base");
        metadata.insert(format!("{arch}.rope.freq_base"), Value::F32(theta));
        return Ok(None);
    }
    if matches!(arch, "glm4moe" | "bailingmoe2" | "minimax-m2") {
        let mut raw = c.clone();
        let mut frac = None;
        for item in ["partial_rotary_factor", "rope_parameters", "rope_scaling"] {
            let v = if item == "partial_rotary_factor" {
                &mut raw[item]
            } else {
                if raw[item].is_null() {
                    continue;
                }
                ensure!(raw[item].is_object(), "Invalid rotary parameters");
                &mut raw[item]["partial_rotary_factor"]
            };
            if !v.is_null() {
                let f = v.as_f64().context("Invalid partial rotation")?;
                ensure!(frac.is_none_or(|p| p == f), "Conflicting rotary fractions");
                frac = Some(f);
                *v = Json::Null;
            }
        }
        let n = if arch == "minimax-m2" {
            let n = c["rotary_dim"]
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .context("Invalid rotary_dim")?;
            ensure!(
                frac.is_none_or(|p| p * dim as f64 == n as f64),
                "Conflicting rotary_dim"
            );
            n
        } else {
            let size = frac.unwrap_or(0.5) * dim as f64;
            ensure!(size.fract() == 0., "Non-integral rotation width");
            size as u32
        };
        ensure!(
            n > 0 && n <= dim && n.is_multiple_of(2),
            "Unsupported rotary dimension"
        );
        metadata.insert(format!("{arch}.rope.dimension_count"), Value::U32(n));
        return rotary(&raw, arch, n, metadata);
    }
    rotary(c, arch, dim, metadata)
}

impl Inventory<'_> {
    fn first(&self, alternatives: &[String]) -> Result<String> {
        alternatives
            .iter()
            .find(|key| self.pending.contains_key(key.as_str()))
            .cloned()
            .with_context(|| format!("Missing tensor {}", alternatives[0]))
    }

    pub(crate) fn nextn(
        &mut self,
        arch: &str,
        src: &str,
        dst: &str,
        h: usize,
        vocab: usize,
    ) -> Result<()> {
        let projection = h.checked_mul(2).context("NextN projection overflow")?;
        for (name, gguf, shape, optional) in [
            ("eh_proj", "eh_proj", vec![h, projection], false),
            ("enorm", "enorm", vec![h], false),
            ("hnorm", "hnorm", vec![h], false),
            ("shared_head.norm", "shared_head_norm", vec![h], true),
            ("shared_head.head", "shared_head_head", vec![vocab, h], true),
            ("embed_tokens", "embed_tokens", vec![vocab, h], true),
        ] {
            let key = format!("{src}.{name}.weight");
            if !optional || self.pending.contains_key(key.as_str()) {
                self.plain(&key, &format!("{dst}.nextn.{gguf}.weight"), &shape)?;
            }
        }
        if arch == "bailingmoe2" {
            self.plain(
                &format!("{src}.final_layernorm.weight"),
                &format!("{dst}.layer_output_norm.weight"),
                &[h],
            )?;
        }
        Ok(())
    }

    fn alternate_stack(
        &mut self,
        prefix: &str,
        dst: &str,
        count: usize,
        width: usize,
        h: usize,
        grove: bool,
    ) -> Result<()> {
        for (name, grok, r, c) in [
            ("gate", "linear", width, h),
            ("up", "linear_v", width, h),
            ("down", "linear_1", h, width),
        ] {
            let mut names = Vec::with_capacity(count);
            for id in 0..count {
                let key = if grove {
                    format!("{prefix}.chunk_experts.{id}.{name}_proj.weight")
                } else {
                    format!("{prefix}.moe.{id}.{grok}.weight")
                };
                self.check(&key, &[r, c])?;
                names.push(key)
            }
            let suffix = if grove { "chexps" } else { "exps" };
            self.weights.push(Weight {
                src: names[0].clone(),
                dst: format!("{dst}.ffn_{name}_{suffix}.weight"),
                permute_heads: None,
                transform: Transform::Stack(names),
            });
        }
        Ok(())
    }
}

pub fn plan(config: &Json, tensors: &BTreeMap<String, Tensor>) -> Result<Plan> {
    let ty = config["model_type"]
        .as_str()
        .context("Missing model_type")?;
    let class = config["architectures"][0].as_str();
    let &(_, _, arch) = MODELS
        .iter()
        .find(|entry| entry.1 == ty && class.is_none_or(|c| c == entry.0))
        .context("Unknown MoE architecture")?;
    let dots = arch == "dots1";
    let small = arch == "smallthinker";
    let ling = arch == "bailingmoe";
    let ling2 = arch == "bailingmoe2";
    let glm = arch == "glm4moe";
    let hun = arch == "hunyuan-moe";
    let phi = arch == "phimoe";
    let grok = arch == "grok";
    let mini = arch == "minimax-m2";
    let grove = arch == "grovemoe";
    let gran = arch == "granitemoe";
    let deep = arch == "deepseek";
    let qwen2 = arch == "qwen2moe";
    let qwen3 = arch == "qwen3moe";
    let qwen = qwen2 || qwen3;
    let olmo = arch == "olmoe";
    let mellum = arch == "mellum";
    let arctic = arch == "arctic";
    let ernie = ty == "ernie4_5_moe";
    let mixtral = ty == "mixtral";
    let permute = mixtral || gran || deep || arctic;
    let uint = |key: &str, default: Option<usize>| -> Result<usize> {
        if config[key].is_null() {
            return default.with_context(|| format!("Missing {key}"));
        }
        let n = config[key]
            .as_u64()
            .and_then(|x| u32::try_from(x).ok())
            .with_context(|| format!("Invalid {key}"))?;
        Ok(n as usize)
    };
    let boolean = |key: &str, default: bool| -> Result<bool> {
        if config[key].is_null() {
            Ok(default)
        } else {
            config[key]
                .as_bool()
                .with_context(|| format!("Invalid {key}"))
        }
    };
    let positive = |key: &str, default: Option<f32>| -> Result<f32> {
        let n = if config[key].is_null() {
            default
        } else {
            config[key].as_f64().map(|x| x as f32)
        };
        n.filter(|v| v.is_finite() && *v > 0.)
            .with_context(|| format!("Missing or invalid {key}"))
    };

    let h = uint("hidden_size", None)?;
    let ff = uint(
        if small {
            "moe_ffn_hidden_size"
        } else {
            "intermediate_size"
        },
        None,
    )?;
    let vocab = uint("vocab_size", None)?;
    let layers = uint("num_hidden_layers", None)?;
    let next = if glm || ling2 {
        uint("num_nextn_predict_layers", Some(0))?
    } else {
        0
    };
    ensure!(next <= 1, "Unsupported number of NextN layers");
    let ctx = uint("max_position_embeddings", None)?;
    let heads = uint("num_attention_heads", None)?;
    let kv = uint("num_key_value_heads", Some(heads))?;
    ensure!(
        (1..=512).contains(&layers) && h > 0 && ff > 0 && ctx > 0 && vocab > 0,
        "Invalid MoE decoder dimensions"
    );
    ensure!(
        heads > 0 && kv > 0 && heads % kv == 0,
        "Invalid attention head counts"
    );
    ensure!(
        !config["head_dim"].is_null() || h % heads == 0,
        "Invalid head width"
    );
    let dim = uint("head_dim", Some(h / heads))?;
    let q = heads.checked_mul(dim).context("Attention size overflow")?;
    let k = kv * dim;
    ensure!(
        dim > 0
            && dim % 2 == 0
            && q <= u32::MAX as usize
            && (qwen3 || mellum || glm || mini || small || grove || q == h)
            && (!dots || kv == heads)
            && (!olmo || k == h),
        "Unsupported {arch} head dimensions"
    );
    // HF aliases differ between model families and transformers versions.
    let alias = |key: &str, alt: &str| -> Result<usize> {
        if config[key].is_null() {
            return uint(alt, None);
        }
        let v = uint(key, None)?;
        ensure!(uint(alt, Some(v))? == v, "Conflicting {key} and {alt}");
        Ok(v)
    };
    // HunYuan publishes per-layer arrays. This GGUF graph has uniform widths and routing.
    let uniform = |key: &str| -> Result<usize> {
        let Some(a) = config[key].as_array() else {
            return uint(key, None);
        };
        ensure!(
            a.len() == layers && a.iter().all(|v| v == &a[0]),
            "Non-uniform or incomplete {key}"
        );
        Ok(a[0]
            .as_u64()
            .and_then(|x| u32::try_from(x).ok())
            .context("Invalid uniform expert parameter")? as usize)
    };
    let n = if small {
        uint("moe_num_primary_experts", None)?
    } else if deep || dots || glm {
        uint("n_routed_experts", None)?
    } else if ernie {
        alias("moe_num_experts", "num_experts")?
    } else {
        alias("num_local_experts", "num_experts")?
    };
    let used = if small {
        uint("moe_num_active_primary_experts", None)?
    } else if hun {
        uniform("moe_topk")?
    } else if phi {
        alias("num_experts_per_tok", "num_experts_per_token")?
    } else if ernie {
        alias("moe_k", "num_experts_per_tok")?
    } else {
        uint("num_experts_per_tok", None)?
    };
    ensure!(
        (2..=1024).contains(&n) && (1..=n).contains(&used),
        "Invalid {arch} routing counts"
    );
    let separate_width = qwen || grove || deep || ernie || mellum || dots || glm || ling || ling2;
    let expert_ff = if hun {
        uniform("moe_intermediate_size")?
    } else if grok {
        uint("moe_intermediate_size", Some(ff))?
    } else if separate_width {
        uint("moe_intermediate_size", None)?
    } else {
        ff
    };
    let (dense, shared_count) = if hun {
        (0, uniform("num_shared_expert")?)
    } else if ling || ling2 {
        (
            uint("first_k_dense_replace", Some(0))?,
            uint("num_shared_experts", None)?,
        )
    } else if deep || dots || glm {
        (
            uint("first_k_dense_replace", None)?,
            uint("n_shared_experts", None)?,
        )
    } else if ernie {
        let last = &config["moe_layer_end_index"];
        ensure!(
            uint("moe_layer_interval", Some(1))? == 1
                && (last.is_null() || last == -1 || last.as_u64() == Some((layers - 1) as u64))
                && !boolean("use_bias", false)?,
            "Unsupported ERNIE MoE layout"
        );
        (
            uint("moe_layer_start_index", None)?,
            uint("moe_num_shared_experts", Some(0))?,
        )
    } else {
        (0, 0)
    };
    let shared_unit = if ling2 {
        uint("moe_shared_expert_intermediate_size", Some(expert_ff))?
    } else {
        expert_ff
    };
    let shared_ff = match ty {
        "granitemoeshared" => uint("shared_intermediate_size", Some(0))?,
        "qwen2_moe" => uint("shared_expert_intermediate_size", None)?,
        "hunyuan_v1_moe" => ff,
        "deepseek" | "ernie4_5_moe" | "dots1" | "glm4_moe" | "bailing_moe" => shared_count
            .checked_mul(shared_unit)
            .context("Shared expert width overflow")?,
        _ => 0,
    };
    ensure!(
        expert_ff > 0
            && dense < layers
            && shared_ff <= u32::MAX as usize
            && (!(deep || qwen2 || ling || ling2 || dots) || shared_ff > 0),
        "Invalid expert width or dense prefix"
    );
    ensure!(
        !ling || dense == 0,
        "Bailing V1 requires all layers to be sparse"
    );
    ensure!(
        !ling && !ling2
            || (!boolean("norm_head", false)?
                && !boolean("use_qkv_bias", false)?
                && !boolean("use_bias", false)?),
        "Unsupported normalized head or bias"
    );
    ensure!(
        !hun || (shared_count == 1
            && uint("moe_layer_num_skipped", Some(0))? == 0
            && !boolean("use_mla", false)?
            && !boolean("use_cla", false)?),
        "Unsupported HunYuan variant"
    );
    ensure!(
        !grove || (n.is_multiple_of(2) && used <= n / 2),
        "Invalid Grove chunk routing"
    );

    // Only graphs that consume configurable routing keys can change these defaults.
    let dynamic = dots || glm || ling || ling2;
    let normalized = qwen3
        || gran
        || mixtral
        || arctic
        || ernie
        || mellum
        || dynamic
        || hun
        || small
        || phi
        || grok
        || mini
        || grove;
    let normalize = boolean("norm_topk_prob", normalized)?;
    let scale = positive("routed_scaling_factor", Some(1.))?;
    let groups = uint("n_group", Some(1))?;
    let topgroups = uint("topk_group", Some(1))?;
    let sigmoid_default = glm
        || dots
        || mini
        || ling2
        || (small && !boolean("moe_primary_router_apply_softmax", false)?);
    let mut gate = None;
    for name in [
        "score_function",
        "scoring_func",
        "score_func",
        "moe_router_activation",
        "expert_selection_fn",
    ] {
        if !config[name].is_null() {
            let value = config[name]
                .as_str()
                .context("Expected expert gating function")?;
            ensure!(
                gate.is_none_or(|g| g == value),
                "Conflicting expert gating functions"
            );
            gate = Some(value);
        }
    }
    let sigmoid = match gate {
        None => sigmoid_default,
        Some("softmax") => false,
        Some("sigmoid") => true,
        _ => bail!("Unsupported expert gating function"),
    };
    let correction = config["topk_method"] == "noaux_tc";
    ensure!(
        (dynamic || normalize == normalized)
            && (sigmoid == sigmoid_default || dots || ling2)
            && (config["topk_method"].is_null()
                || config["topk_method"] == "greedy"
                || (correction && sigmoid && dynamic))
            && (groups == 1 && topgroups == 1
                || ((glm || ling2 || dots)
                    && groups > 1
                    && groups <= n / 2
                    && n % groups == 0
                    && (1..groups).contains(&topgroups)
                    && used <= n / groups * topgroups))
            && (dynamic || scale == 1.),
        "Unsupported {arch} routing policy"
    );
    ensure!(
        uint("decoder_sparse_step", Some(1))? == 1
            && uint("moe_layer_freq", Some(1))? == 1
            && (config["mlp_only_layers"].is_null()
                || config["mlp_only_layers"]
                    .as_array()
                    .is_some_and(Vec::is_empty)),
        "Interleaved dense and expert layers are unsupported"
    );
    ensure!(
        config["clip_qkv"].is_null()
            && !boolean("mlp_bias", false)?
            && (config["hidden_act"].is_null()
                || if grok {
                    matches!(config["hidden_act"].as_str(), Some("gelu_new" | "gelu"))
                } else if small {
                    config["hidden_act"] == "relu"
                } else {
                    config["hidden_act"] == "silu" || config["hidden_act"] == "swish"
                }),
        "Unsupported {arch} activation, bias or QKV clipping"
    );
    ensure!(
        mellum
            || small
            || !boolean(
                "use_sliding_window",
                (mixtral || arctic || phi || grok || dots || mini || ling || ling2 || glm)
                    && !config["sliding_window"].is_null()
            )?
            || uint("sliding_window", None)? >= ctx,
        "Sliding window is unsupported for {arch}"
    );
    if !mellum && !config["layer_types"].is_null() {
        let kinds = config["layer_types"]
            .as_array()
            .context("Invalid layer_types")?;
        ensure!(
            kinds.len() == layers && kinds.iter().all(|v| v == "full_attention"),
            "Unsupported layer_types"
        );
    }
    let attn_bias = !glm && boolean("attention_bias", phi)?;
    ensure!(
        !phi || attn_bias && boolean("lm_head_bias", true)?,
        "PhiMoE requires bias tensors"
    );
    ensure!(
        gran || phi || !attn_bias,
        "Unsupported {arch} attention_bias"
    );
    let qkv_bias = if glm {
        boolean("attention_bias", true)?
    } else if qwen2 {
        boolean("qkv_bias", true)?
    } else {
        attn_bias
    };
    let tied = boolean("tie_word_embeddings", false)?;
    let mut metadata = BTreeMap::from([("general.architecture".into(), Value::Str(arch.into()))]);
    for (key, value) in [
        ("vocab_size", vocab),
        ("context_length", ctx),
        ("embedding_length", h),
        ("feed_forward_length", if hun { expert_ff } else { ff }),
        ("block_count", layers + next),
        ("attention.head_count", heads),
        ("attention.head_count_kv", kv),
        ("attention.key_length", dim),
        ("attention.value_length", dim),
        ("rope.dimension_count", dim),
        ("expert_count", n),
        ("expert_used_count", used),
    ] {
        metadata.insert(format!("{arch}.{key}"), Value::U32(value as u32));
    }
    metadata.insert(
        format!("{arch}.attention.layer_norm_rms_epsilon"),
        Value::F32(positive("rms_norm_eps", olmo.then_some(1e-5))?),
    );
    if separate_width || hun || grok || small || mini {
        metadata.insert(
            format!("{arch}.expert_feed_forward_length"),
            Value::U32(expert_ff as u32),
        );
    }
    if deep || ernie || dynamic || hun {
        metadata.insert(
            format!("{arch}.expert_shared_count"),
            Value::U32(shared_count as u32),
        );
        metadata.insert(
            format!("{arch}.leading_dense_block_count"),
            Value::U32(dense as u32),
        );
    }
    if ernie {
        metadata.insert(format!("{arch}.interleave_moe_layer_step"), Value::U32(1));
    }
    if deep {
        metadata.insert("deepseek.expert_weights_scale".into(), Value::F32(1.));
    } else if shared_ff > 0 {
        metadata.insert(
            format!("{arch}.expert_shared_feed_forward_length"),
            Value::U32(if ling2 {
                shared_unit as u32
            } else {
                shared_ff as u32
            }),
        );
    }
    if dynamic || mini || small {
        metadata.insert(
            format!("{arch}.expert_gating_func"),
            Value::U32(if sigmoid { 2 } else { 1 }),
        );
        metadata.insert(
            format!("{arch}.expert_weights_norm"),
            Value::Bool(normalize),
        );
        metadata.insert(format!("{arch}.expert_weights_scale"), Value::F32(scale));
        if groups > 1 {
            metadata.insert(
                format!("{arch}.expert_group_count"),
                Value::U32(groups as u32),
            );
            metadata.insert(
                format!("{arch}.expert_group_used_count"),
                Value::U32(topgroups as u32),
            );
        }
    }
    if next > 0 {
        metadata.insert(
            format!("{arch}.nextn_predict_layers"),
            Value::U32(next as u32),
        );
    }
    if grok {
        for (key, dst, default) in [
            ("embedding_multiplier_scale", "embedding_scale", None),
            ("output_multiplier_scale", "logit_scale", None),
            (
                "attn_output_multiplier",
                "attention.output_scale",
                Some((dim as f32).sqrt().recip()),
            ),
            (
                "attn_logit_softcapping",
                "attn_logit_softcapping",
                Some(30.),
            ),
            (
                "router_logit_softcapping",
                "router_logit_softcapping",
                Some(30.),
            ),
            ("final_logit_softcapping", "final_logit_softcapping", None),
        ] {
            if key != "final_logit_softcapping" || !config[key].is_null() {
                metadata.insert(format!("{arch}.{dst}"), Value::F32(positive(key, default)?));
            }
        }
        ensure!(
            config["rope_type"].is_null() && config["attn_temperature_len"].is_null(),
            "Unsupported Grok extended-context settings"
        );
    }
    if grove {
        metadata.insert(
            "grovemoe.expert_chunk_feed_forward_length".into(),
            Value::U32(dim as u32),
        );
        metadata.insert("grovemoe.experts_per_group".into(), Value::U32(2));
        metadata.insert("grovemoe.expert_group_scale".into(), Value::F32(0.05));
    }
    if small {
        smallthinker_sliding(config, layers, &mut metadata)?;
    }
    if gran {
        for (src, dst) in [
            ("attention_multiplier", "attention.scale"),
            ("logits_scaling", "logit_scale"),
            ("embedding_multiplier", "embedding_scale"),
            ("residual_multiplier", "residual_scale"),
        ] {
            metadata.insert(
                format!("{arch}.{dst}"),
                Value::F32(positive(src, Some(1.))?),
            );
        }
    }
    let rope_freqs = if mellum {
        mellum_rotary(config, layers, dim as u32, &mut metadata)?;
        None
    } else {
        expert_rope(config, arch, dim as u32, &mut metadata)?
    };

    let mut inv = Inventory {
        pending: tensors.iter().map(|(name, t)| (name.as_str(), t)).collect(),
        weights: Vec::with_capacity(tensors.len()),
    };
    let root = if ernie && tensors.contains_key("ernie.embed_tokens.weight") {
        "ernie"
    } else {
        "model"
    };
    let derived = format!("{root}.rotary_emb.inv_freq");
    if inv.pending.contains_key(derived.as_str()) {
        inv.check(&derived, &[dim / 2])?;
    }
    let grok1 = grok && tensors.contains_key("transformer.in_out_embed.weight");
    let embeddings = if grok1 {
        "transformer.in_out_embed.weight".to_owned()
    } else if ling || ling2 {
        inv.first(&[
            "model.word_embeddings.weight".into(),
            "model.embed_tokens.weight".into(),
        ])?
    } else {
        format!("{root}.embed_tokens.weight")
    };
    let norm = if grok1 {
        "transformer.rms_norm.weight".into()
    } else if ling || ling2 {
        inv.first(&[
            "model.norm.weight".into(),
            "model.final_layernorm.weight".into(),
        ])?
    } else {
        format!("{root}.norm.weight")
    };
    inv.plain(&embeddings, "token_embd.weight", &[vocab, h])?;
    inv.plain(&norm, "output_norm.weight", &[h])?;
    if phi {
        inv.plain("model.norm.bias", "output_norm.bias", &[h])?;
        inv.plain("lm_head.bias", "output.bias", &[vocab])?;
    }
    let tied = tied || (grok1 && !tensors.contains_key("lm_head.weight"));
    if tied {
        if inv.pending.contains_key("lm_head.weight") {
            inv.check("lm_head.weight", &[vocab, h])?;
        }
        // These llama.cpp graphs always require a separate output tensor.
        if olmo || qwen2 || mellum || phi || dots || ling || ling2 || mini {
            inv.weights.push(Weight {
                src: embeddings,
                dst: "output.weight".into(),
                permute_heads: None,
                transform: Transform::Identity,
            });
        }
    } else {
        inv.plain("lm_head.weight", "output.weight", &[vocab, h])?;
    }
    for i in 0..layers + next {
        let src = if grok1 {
            format!("transformer.decoder_layer.{i}")
        } else {
            format!("{root}.layers.{i}")
        };
        let dst = format!("blk.{i}");
        let derived = format!("{src}.self_attn.rotary_emb.inv_freq");
        if inv.pending.contains_key(derived.as_str()) {
            inv.check(&derived, &[dim / 2])?;
        }
        if i >= layers {
            inv.nextn(arch, &src, &dst, h, vocab)?
        }
        if grok {
            for (one, two, key) in [
                ("rms_norm", "pre_attn_norm", "attn_norm"),
                ("rms_norm_1", "post_attn_norm", "attn_output_norm"),
                ("rms_norm_2", "pre_moe_norm", "ffn_norm"),
                ("rms_norm_3", "post_moe_norm", "post_ffw_norm"),
            ] {
                let name = if grok1 { one } else { two };
                inv.plain(
                    &format!("{src}.{name}.weight"),
                    &format!("{dst}.{key}.weight"),
                    &[h],
                )?;
            }
        } else {
            inv.plain(
                &format!("{src}.input_layernorm.weight"),
                &format!("{dst}.attn_norm.weight"),
                &[h],
            )?;
        }
        if phi {
            inv.plain(
                &format!("{src}.input_layernorm.bias"),
                &format!("{dst}.attn_norm.bias"),
                &[h],
            )?;
            inv.plain(
                &format!("{src}.post_attention_layernorm.bias"),
                &format!("{dst}.ffn_norm.bias"),
                &[h],
            )?;
        }
        if arctic {
            inv.plain(
                &format!("{src}.residual_layernorm.weight"),
                &format!("{dst}.ffn_norm.weight"),
                &[h],
            )?;
            inv.plain(
                &format!("{src}.post_attention_layernorm.weight"),
                &format!("{dst}.ffn_norm_exps.weight"),
                &[h],
            )?;
            for (name, target) in [("w1", "gate"), ("w2", "down"), ("w3", "up")] {
                inv.plain(
                    &format!("{src}.residual_mlp.{name}.weight"),
                    &format!("{dst}.ffn_{target}.weight"),
                    &[h, h],
                )?;
            }
        } else if !grok {
            let norm = if glm {
                "post_attention_norm"
            } else {
                "ffn_norm"
            };
            inv.plain(
                &format!("{src}.post_attention_layernorm.weight"),
                &format!("{dst}.{norm}.weight"),
                &[h],
            )?;
        }
        if qwen3
            || olmo
            || mellum
            || dots
            || ling2
            || hun
            || mini
            || grove
            || (glm && boolean("use_qk_norm", false)?)
        {
            for (key, word, size) in [("q", "query", q), ("k", "key", k)] {
                let source = inv.first(&[
                    format!("{src}.self_attn.{key}_norm.weight"),
                    format!("{src}.self_attn.{key}_layernorm.weight"),
                    format!("{src}.self_attn.{word}_layernorm.weight"),
                    format!("{src}.attention.{word}_layernorm.weight"),
                ])?;
                inv.plain(
                    &source,
                    &format!("{dst}.attn_{key}_norm.weight"),
                    &[if olmo || mini { size } else { dim }],
                )?;
            }
        }
        if ling || ling2 {
            let key = format!("{src}.attention.query_key_value.weight");
            let packed = k
                .checked_mul(2)
                .and_then(|v| v.checked_add(q))
                .context("QKV size overflow")?;
            if ling2 {
                inv.plain(&key, &format!("{dst}.attn_qkv.weight"), &[packed, h])?
            } else {
                inv.check(&key, &[packed, h])?;
                for (name, start, len, shuffle) in [
                    ("q", 0, q, Some(heads)),
                    ("k", q, k, Some(kv)),
                    ("v", q + k, k, None),
                ] {
                    inv.weights.push(Weight {
                        src: key.clone(),
                        dst: format!("{dst}.attn_{name}.weight"),
                        permute_heads: shuffle,
                        transform: Transform::SliceRows(start, len),
                    });
                }
            }
            inv.plain(
                &format!("{src}.attention.dense.weight"),
                &format!("{dst}.attn_output.weight"),
                &[h, q],
            )?;
        } else {
            for (key, target, rows, cols, shuffle, bias) in [
                ("q", "q", q, h, permute.then_some(heads), qkv_bias),
                ("k", "k", k, h, permute.then_some(kv), qkv_bias),
                ("v", "v", k, h, None, qkv_bias),
                ("o", "output", h, q, None, attn_bias),
            ] {
                let source = if grok1 {
                    let name = match key {
                        "q" => "query",
                        "k" => "key",
                        "v" => "value",
                        _ => "linear",
                    };
                    format!("{src}.multi_head_attention.{name}")
                } else if mini
                    && key == "o"
                    && tensors.contains_key(&format!("{src}.self_attn.out_proj.weight"))
                {
                    format!("{src}.self_attn.out_proj")
                } else {
                    format!("{src}.self_attn.{key}_proj")
                };
                let target = format!("{dst}.attn_{target}");
                inv.add(
                    &format!("{source}.weight"),
                    &format!("{target}.weight"),
                    &[rows, cols],
                    shuffle,
                    Transform::Identity,
                )?;
                if bias {
                    inv.add(
                        &format!("{source}.bias"),
                        &format!("{target}.bias"),
                        &[rows],
                        shuffle,
                        Transform::Identity,
                    )?;
                }
            }
        }
        if i < dense {
            inv.mlp(&format!("{src}.mlp"), &dst, "", ff, h)?;
            continue;
        }
        let legacy = format!("{src}.block_sparse_moe");
        if grok1 {
            inv.add(
                &format!("{src}.router.weight"),
                &format!("{dst}.ffn_gate_inp.weight"),
                &[n, h],
                None,
                Transform::F32,
            )?;
            inv.alternate_stack(&src, &dst, n, expert_ff, h, false)?;
            continue;
        }
        let block = if gran
            || phi
            || grok
            || mini
            || small
            || arctic
            || (mixtral
                && inv
                    .pending
                    .contains_key(format!("{legacy}.gate.weight").as_str()))
        {
            legacy
        } else {
            format!("{src}.mlp")
        };
        let router = if hun {
            "gate.wg"
        } else if small {
            "primary_router"
        } else if gran {
            if inv
                .pending
                .contains_key(format!("{block}.router.layer.weight").as_str())
            {
                "router.layer"
            } else {
                "router"
            }
        } else {
            "gate"
        };
        inv.add(
            &format!("{block}.{router}.weight"),
            &format!("{dst}.ffn_gate_inp.weight"),
            &[n, h],
            None,
            Transform::F32,
        )?;
        if ernie {
            for name in ["moe_statics", "gate.moe_statics"] {
                let path = format!("{block}.{name}.e_score_correction_bias");
                if let Some(t) = inv.pending.get(path.as_str()) {
                    let target = format!("{dst}.exp_probs_b.bias");
                    if t.shape == [n] {
                        inv.plain(&path, &target, &[n])?;
                    } else {
                        inv.add(&path, &target, &[1, n], None, Transform::Squeeze)?;
                    }
                    break;
                }
            }
        }
        if dots || ling2 || glm || mini {
            let bias = inv.first(
                &[
                    "gate.e_score_correction_bias",
                    "gate.expert_bias",
                    "e_score_correction_bias",
                    "gate.e_score_correction.bias",
                    "e_score_correction.bias",
                ]
                .map(|s| format!("{block}.{s}")),
            );
            let required =
                glm || mini || correction || boolean("moe_router_enable_expert_bias", false)?;
            if required || bias.is_ok() {
                inv.plain(&bias?, &format!("{dst}.exp_probs_b.bias"), &[n])?;
            }
        }
        inv.routed(&block, &dst, n, expert_ff, h)?;
        if grove {
            inv.alternate_stack(&block, &dst, n / 2, dim, h, true)?;
            // Grove's original router records an unused training statistic.
            let bias = format!("{block}.gate.expert_bias");
            if tensors.contains_key(&bias) {
                inv.check(&bias, &[n])?;
            }
        }
        if grok && tensors.contains_key(&format!("{src}.mlp.gate_proj.weight")) {
            inv.mlp(&format!("{src}.mlp"), &dst, "", ff, h)?;
        }
        if qwen2 {
            inv.add(
                &format!("{block}.shared_expert_gate.weight"),
                &format!("{dst}.ffn_gate_inp_shexp.weight"),
                &[1, h],
                None,
                Transform::Squeeze,
            )?;
            inv.mlp(
                &format!("{block}.shared_expert"),
                &dst,
                "_shexp",
                shared_ff,
                h,
            )?;
        } else if deep || hun || ((ernie || dynamic) && shared_ff > 0) {
            let prefix = if hun {
                "shared_mlp"
            } else if tensors.contains_key(&format!("{block}.shared_expert.gate_proj.weight")) {
                "shared_expert"
            } else {
                "shared_experts"
            };
            inv.mlp(&format!("{block}.{prefix}"), &dst, "_shexp", shared_ff, h)?;
        } else if shared_ff > 0 {
            inv.split(
                &format!("{src}.shared_mlp.input_linear.weight"),
                &dst,
                "shexp",
                &[shared_ff.checked_mul(2).context("Shared MLP overflow")?, h],
            )?;
            inv.plain(
                &format!("{src}.shared_mlp.output_linear.weight"),
                &format!("{dst}.ffn_down_shexp.weight"),
                &[h, shared_ff],
            )?;
        }
    }
    if let Some(name) = inv.pending.keys().next() {
        bail!("Unexpected {arch} tensor {name}");
    }
    Ok(Plan {
        arch: arch.into(),
        metadata,
        tensors: inv.weights,
        vocab,
        rope_freqs,
        longrope: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::source::Dtype;
    use serde_json::json;

    fn fixture(ty: &str) -> (Json, BTreeMap<String, Tensor>) {
        let mut cfg = json!({
            "model_type": ty, "hidden_size":32, "vocab_size":256, "max_position_embeddings":512,
            "num_hidden_layers":1, "num_attention_heads":4, "num_key_value_heads":2, "head_dim":8,
            "rms_norm_eps":1e-5, "intermediate_size":64, "num_experts_per_tok":2
        });
        let mut inputs = BTreeMap::new();
        let mut tensor = |name: &str, shape: &[usize]| {
            inputs.insert(
                name.to_string(),
                Tensor {
                    path: Default::default(),
                    offset: 0,
                    shape: shape.to_vec(),
                    dtype: Dtype::BF16,
                },
            );
        };
        tensor("model.embed_tokens.weight", &[256, 32]);
        tensor("model.norm.weight", &[32]);
        tensor("lm_head.weight", &[256, 32]);
        let mut layer =
            |name: &str, shape: &[usize]| tensor(&format!("model.layers.0.{name}"), shape);
        layer("input_layernorm.weight", &[32]);
        layer("post_attention_layernorm.weight", &[32]);
        let mut q = 32;
        let mut k = 16;
        let mut norm = None;
        match ty {
            "olmoe" => {
                cfg["num_key_value_heads"] = json!(4);
                k = 32;
                norm = Some(32);
            }
            "qwen3_moe" | "mellum" => {
                cfg["head_dim"] = json!(12);
                q = 48;
                k = 24;
                norm = Some(12);
            }
            _ => {}
        }
        if let Some(d) = norm {
            layer("self_attn.q_norm.weight", &[d]);
            layer("self_attn.k_norm.weight", &[d]);
        }
        for (name, rows, cols) in [("q", q, 32), ("k", k, 32), ("v", k, 32), ("o", 32, q)] {
            layer(&format!("self_attn.{name}_proj.weight"), &[rows, cols]);
            if ty == "qwen2_moe" && name != "o" {
                layer(&format!("self_attn.{name}_proj.bias"), &[rows]);
            }
        }
        match ty {
            "arctic" | "mixtral" => {
                cfg["num_local_experts"] = json!(12);
                if ty == "arctic" {
                    layer("residual_layernorm.weight", &[32]);
                    for proj in ["w1", "w2", "w3"] {
                        layer(&format!("residual_mlp.{proj}.weight"), &[32, 32]);
                    }
                }
                layer("block_sparse_moe.gate.weight", &[12, 32]);
                for i in 0..12 {
                    for (proj, r, c) in [("w1", 64, 32), ("w2", 32, 64), ("w3", 64, 32)] {
                        layer(
                            &format!("block_sparse_moe.experts.{i}.{proj}.weight"),
                            &[r, c],
                        );
                    }
                }
            }
            "granitemoe" | "granitemoeshared" => {
                cfg["num_local_experts"] = json!(12);
                cfg["logits_scaling"] = json!(3.25);
                layer("block_sparse_moe.router.layer.weight", &[12, 32]);
                layer("block_sparse_moe.input_linear.weight", &[12, 128, 32]);
                layer("block_sparse_moe.output_linear.weight", &[12, 32, 64]);
                if ty == "granitemoeshared" {
                    cfg["shared_intermediate_size"] = json!(128);
                    layer("shared_mlp.input_linear.weight", &[256, 32]);
                    layer("shared_mlp.output_linear.weight", &[32, 128]);
                }
            }
            _ => {
                let width = if ty == "olmoe" { 64 } else { 16 };
                if ty != "olmoe" {
                    cfg["moe_intermediate_size"] = json!(width);
                }
                match ty {
                    "deepseek" => {
                        cfg["n_routed_experts"] = json!(12);
                        cfg["n_shared_experts"] = json!(2);
                        cfg["first_k_dense_replace"] = json!(0);
                    }
                    "ernie4_5_moe" => {
                        cfg["moe_num_experts"] = json!(12);
                        cfg["moe_num_shared_experts"] = json!(2);
                        cfg["moe_k"] = json!(2);
                        cfg["moe_layer_start_index"] = json!(0);
                        layer("mlp.gate.moe_statics.e_score_correction_bias", &[1, 12]);
                    }
                    _ => cfg["num_experts"] = json!(12),
                }
                if ty == "mellum" {
                    cfg["layer_types"] = json!(["sliding_attention"]);
                    cfg["sliding_window"] = json!(128);
                }
                layer("mlp.gate.weight", &[12, 32]);
                layer("mlp.experts.gate_up_proj", &[12, 2 * width, 32]);
                layer("mlp.experts.down_proj", &[12, 32, width]);
                if matches!(ty, "deepseek" | "ernie4_5_moe" | "qwen2_moe") {
                    let prefix = if ty == "qwen2_moe" {
                        cfg["shared_expert_intermediate_size"] = json!(32);
                        layer("mlp.shared_expert_gate.weight", &[1, 32]);
                        "shared_expert"
                    } else {
                        "shared_experts"
                    };
                    for proj in ["down", "gate", "up"] {
                        layer(&format!("mlp.{prefix}.{proj}_proj.weight"), &[32, 32]);
                    }
                }
            }
        }
        (cfg, inputs)
    }

    #[test]
    fn routing_graphs_pack_and_permute_only_their_own_tensors() {
        for &(_, ty, arch) in MODELS {
            if matches!(
                arch,
                "dots1"
                    | "smallthinker"
                    | "bailingmoe"
                    | "bailingmoe2"
                    | "glm4moe"
                    | "hunyuan-moe"
                    | "phimoe"
                    | "grok"
                    | "minimax-m2"
                    | "grovemoe"
            ) {
                continue;
            }
            let (cfg, tensors) = fixture(ty);
            let p = plan(&cfg, &tensors).unwrap_or_else(|e| panic!("{ty}: {e}"));
            assert_eq!(p.arch, arch);
            assert!(matches!(
                p.metadata[&format!("{arch}.expert_count")],
                Value::U32(12)
            ));
            assert!(matches!(
                p.metadata[&format!("{arch}.expert_used_count")],
                Value::U32(2)
            ));
            let find = |key: &str| {
                p.tensors
                    .iter()
                    .find(|w| w.dst == format!("blk.0.{key}.weight"))
                    .unwrap()
            };
            let shuffles = matches!(arch, "llama" | "granitemoe" | "deepseek" | "arctic");
            assert_eq!(find("attn_q").permute_heads, shuffles.then_some(4));
            assert_eq!(find("attn_k").permute_heads, shuffles.then_some(2));
            assert!(matches!(find("ffn_gate_inp").transform, Transform::F32));
            if matches!(ty, "mixtral" | "arctic") {
                let Transform::Stack(names) = &find("ffn_down_exps").transform else {
                    panic!()
                };
                assert_eq!(names.len(), 12);
                for (id, name) in names.iter().enumerate() {
                    assert!(name.ends_with(&format!(".{id}.w2.weight")));
                }
            } else {
                assert!(matches!(
                    find("ffn_gate_exps").transform,
                    Transform::ExpertHalf(0)
                ));
                assert!(matches!(
                    find("ffn_up_exps").transform,
                    Transform::ExpertHalf(1)
                ));
            }
            match ty {
                "granitemoeshared" => {
                    assert!(matches!(
                        find("ffn_gate_shexp").transform,
                        Transform::ExpertHalf(0)
                    ));
                    assert!(matches!(
                        p.metadata["granitemoe.logit_scale"],
                        Value::F32(3.25)
                    ));
                }
                "qwen2_moe" => assert!(matches!(
                    find("ffn_gate_inp_shexp").transform,
                    Transform::Squeeze
                )),
                "ernie4_5_moe" => {
                    assert!(p.tensors.iter().any(|w| w.dst == "blk.0.exp_probs_b.bias"))
                }
                "mellum" => assert!(
                    matches!(&p.metadata["mellum.attention.sliding_window_pattern"],
                    Value::Bools(bits) if bits == &[true])
                ),
                _ => {}
            }
        }
    }

    #[test]
    fn refuses_missing_or_malformed_experts_and_incompatible_routing() {
        let (cfg, mut t) = fixture("mixtral");
        t.remove("model.layers.0.block_sparse_moe.experts.10.w2.weight");
        assert!(plan(&cfg, &t).is_err());
        let (mut cfg, mut t) = fixture("qwen3_moe");
        cfg["norm_topk_prob"] = json!(false);
        assert!(plan(&cfg, &t).is_err());
        cfg["norm_topk_prob"] = json!(true);
        cfg["num_experts_per_tok"] = json!(13);
        assert!(plan(&cfg, &t).is_err());
        cfg["num_experts_per_tok"] = json!(4);
        let packed = "model.layers.0.mlp.experts.gate_up_proj";
        t.get_mut(packed).unwrap().shape[1] -= 1;
        assert!(plan(&cfg, &t).is_err());
        t.get_mut(packed).unwrap().shape[1] += 1;
        t.insert(
            "model.layers.0.mlp.experts.0.up_proj.weight".into(),
            t[packed].clone(),
        );
        assert!(plan(&cfg, &t).is_err());
    }

    #[test]
    fn aliases_prefixes_and_mandatory_tied_output() {
        let (mut cfg, t) = fixture("qwen3_moe");
        cfg["num_experts"] = Json::Null;
        cfg["num_local_experts"] = json!(12);
        plan(&cfg, &t).unwrap();
        cfg["num_experts"] = json!(4);
        assert!(plan(&cfg, &t).is_err());
        cfg["num_experts"] = json!(12);
        cfg["topk_method"] = json!("group_limited_greedy");
        assert!(plan(&cfg, &t).is_err());

        let (cfg, t) = fixture("ernie4_5_moe");
        let renamed = t
            .into_iter()
            .map(|(key, val)| (key.replacen("model.", "ernie.", 1), val))
            .collect();
        plan(&cfg, &renamed).unwrap();

        let (mut cfg, mut t) = fixture("qwen2_moe");
        cfg["tie_word_embeddings"] = json!(true);
        t.remove("lm_head.weight");
        let p = plan(&cfg, &t).unwrap();
        assert!(p
            .tensors
            .iter()
            .any(|w| w.dst == "output.weight" && w.src == "model.embed_tokens.weight"));
    }

    #[test]
    fn dense_prefix_and_per_expert_safetensors_can_coexist() {
        let (mut cfg, mut t) = fixture("deepseek");
        cfg["num_hidden_layers"] = json!(2);
        cfg["first_k_dense_replace"] = json!(1);
        let (layer, dense) = ("model.layers.0.", "model.layers.0.mlp.");
        for (name, tensor) in t.clone() {
            if name.starts_with(layer) {
                t.insert(name.replace(layer, "model.layers.1."), tensor);
            }
            if name.starts_with(dense) {
                t.remove(&name);
            }
        }
        t.remove("model.layers.1.mlp.experts.gate_up_proj");
        t.remove("model.layers.1.mlp.experts.down_proj");
        for (proj, rows, cols) in [("down", 32, 64), ("up", 64, 32), ("gate", 64, 32)] {
            let mut item = t["lm_head.weight"].clone();
            item.shape = vec![rows, cols];
            t.insert(format!("{dense}{proj}_proj.weight"), item.clone());
            item.shape = if proj == "down" {
                vec![32, 16]
            } else {
                vec![16, 32]
            };
            for i in 0..12 {
                t.insert(
                    format!("model.layers.1.mlp.experts.{i}.{proj}_proj.weight"),
                    item.clone(),
                );
            }
        }
        let p = plan(&cfg, &t).unwrap();
        assert!(p.tensors.iter().any(|w| w.dst == "blk.0.ffn_down.weight"));
        assert!(p
            .tensors
            .iter()
            .any(|w| w.dst == "blk.1.ffn_down_exps.weight"));
        assert!(matches!(
            p.metadata["deepseek.leading_dense_block_count"],
            Value::U32(1)
        ));
    }
    fn sparse_fixture(class: &str, ty: &str, arch: &str) -> (Json, BTreeMap<String, Tensor>) {
        let mut c = json!({"architectures":[class],"model_type":ty,"hidden_size":32,"num_attention_heads":4,
            "num_key_value_heads":2,"vocab_size":256,"intermediate_size":64,"rms_norm_eps":1e-5,
            "max_position_embeddings":512,"num_hidden_layers":1,"num_experts_per_tok":2,"num_experts":12});
        let mut t = BTreeMap::new();
        let mut put = |name: &str, dims: &[usize]| {
            t.insert(
                name.to_owned(),
                Tensor {
                    path: Default::default(),
                    offset: 0,
                    shape: dims.to_vec(),
                    dtype: Dtype::F32,
                },
            );
        };
        let ling = matches!(arch, "bailingmoe" | "bailingmoe2");
        let glm = arch == "glm4moe";
        let dot = arch == "dots1";
        let hun = arch == "hunyuan-moe";
        let phi = arch == "phimoe";
        let mini = arch == "minimax-m2";
        let small = arch == "smallthinker";
        let grok = arch == "grok";
        let grove = arch == "grovemoe";
        put(
            if ling {
                "model.word_embeddings.weight"
            } else {
                "model.embed_tokens.weight"
            },
            &[256, 32],
        );
        put("model.norm.weight", &[32]);
        put("lm_head.weight", &[256, 32]);
        if phi {
            put("lm_head.bias", &[256]);
            put("model.norm.bias", &[32]);
        }
        let mut layer = |name: &str, dims: &[usize]| {
            put(&format!("model.layers.0.{name}"), dims);
        };
        if grok {
            c["hidden_act"] = json!("gelu_new");
            c["embedding_multiplier_scale"] = json!(4.0);
            c["output_multiplier_scale"] = json!(0.5);
            for name in [
                "pre_attn_norm",
                "post_attn_norm",
                "pre_moe_norm",
                "post_moe_norm",
            ] {
                layer(&format!("{name}.weight"), &[32]);
            }
        } else {
            layer("input_layernorm.weight", &[32]);
            layer("post_attention_layernorm.weight", &[32]);
        }
        if phi {
            layer("input_layernorm.bias", &[32]);
            layer("post_attention_layernorm.bias", &[32]);
        }
        let d = if mini || glm || grove { 16 } else { 8 };
        let k = if dot { 4 } else { 2 };
        c["num_key_value_heads"] = json!(k);
        c["head_dim"] = json!(d);
        if dot || grove || mini || hun || arch == "bailingmoe2" {
            let (qn, kn) = if arch == "bailingmoe2" {
                (
                    "attention.query_layernorm.weight",
                    "attention.key_layernorm.weight",
                )
            } else {
                ("self_attn.q_norm.weight", "self_attn.k_norm.weight")
            };
            layer(qn, &[if mini { 4 * d } else { d }]);
            layer(kn, &[if mini { k * d } else { d }]);
        }
        if ling {
            layer("attention.query_key_value.weight", &[64, 32]);
            layer("attention.dense.weight", &[32, 32]);
        } else {
            for (name, r, n) in [
                ("q", 4 * d, 32),
                ("k", k * d, 32),
                ("v", k * d, 32),
                ("o", 32, 4 * d),
            ] {
                layer(&format!("self_attn.{name}_proj.weight"), &[r, n]);
                if phi || (glm && name != "o") {
                    layer(&format!("self_attn.{name}_proj.bias"), &[r])
                }
            }
        }
        if glm || dot {
            c["n_routed_experts"] = json!(12);
            c["first_k_dense_replace"] = json!(0);
            c["n_shared_experts"] = json!(2);
            c["scoring_func"] = json!("sigmoid");
            c["topk_method"] = json!("noaux_tc");
            layer("mlp.gate.e_score_correction_bias", &[12]);
        }
        if ling {
            c["num_shared_experts"] = json!(2)
        }
        if arch == "bailingmoe2" {
            c["n_group"] = json!(3);
            c["topk_group"] = json!(2);
            layer("mlp.gate.expert_bias", &[12]);
        }
        if hun {
            c["moe_topk"] = json!([2]);
            c["num_shared_expert"] = json!([1]);
            c["moe_intermediate_size"] = json!([64]);
        }
        let width = if ling || dot || glm || grove {
            c["moe_intermediate_size"] = json!(16);
            16
        } else {
            64
        };
        if mini {
            c["rotary_dim"] = json!(8);
            layer("block_sparse_moe.e_score_correction_bias", &[12]);
        }
        if small {
            c["moe_num_primary_experts"] = json!(12);
            c["moe_num_active_primary_experts"] = json!(2);
            c["moe_ffn_hidden_size"] = json!(64);
        }
        let router = if hun {
            "mlp.gate.wg"
        } else if small {
            "block_sparse_moe.primary_router"
        } else if mini || phi || grok {
            "block_sparse_moe.gate"
        } else {
            "mlp.gate"
        };
        layer(&format!("{router}.weight"), &[12, 32]);
        for (proj, old, r, n) in [
            ("gate", "w1", width, 32),
            ("up", "w3", width, 32),
            ("down", "w2", 32, width),
        ] {
            for i in 0..12 {
                let name = if small {
                    format!("block_sparse_moe.experts.{i}.{proj}.weight")
                } else if mini || phi || grok {
                    format!("block_sparse_moe.experts.{i}.{old}.weight")
                } else {
                    format!("mlp.experts.{i}.{proj}_proj.weight")
                };
                layer(&name, &[r, n]);
            }
            if grove {
                for i in 0..6 {
                    layer(
                        &format!("mlp.chunk_experts.{i}.{proj}_proj.weight"),
                        if proj == "down" { &[32, 16] } else { &[16, 32] },
                    );
                }
            }
            if glm || dot || ling {
                layer(&format!("mlp.shared_experts.{proj}_proj.weight"), &[32, 32]);
            }
            if hun {
                layer(&format!("mlp.shared_mlp.{proj}_proj.weight"), &[r, n]);
            }
        }
        (c, t)
    }

    #[test]
    fn additional_routing_layouts_validate_and_reject_incomplete_sources() {
        for &(class, ty, arch) in MODELS {
            if !matches!(
                arch,
                "dots1"
                    | "smallthinker"
                    | "bailingmoe"
                    | "bailingmoe2"
                    | "glm4moe"
                    | "hunyuan-moe"
                    | "phimoe"
                    | "grok"
                    | "minimax-m2"
                    | "grovemoe"
            ) {
                continue;
            }
            let (c, mut t) = sparse_fixture(class, ty, arch);
            let p = crate::model::plan(&c, &t).unwrap_or_else(|e| panic!("{class}: {e}"));
            assert_eq!(p.arch, arch);
            let find = |key: &str| {
                p.tensors
                    .iter()
                    .find(|w| w.dst == format!("blk.0.{key}.weight"))
                    .unwrap()
            };
            let Transform::Stack(names) = &find("ffn_up_exps").transform else {
                panic!()
            };
            assert_eq!(names.len(), 12);
            if arch == "bailingmoe" {
                assert_eq!(find("attn_k").permute_heads, Some(2));
                assert!(matches!(
                    find("attn_k").transform,
                    Transform::SliceRows(32, 16)
                ));
            }
            if arch == "grovemoe" {
                assert!(
                    matches!(&find("ffn_gate_chexps").transform,Transform::Stack(n) if n.len()==6)
                );
            }
            if arch == "bailingmoe2" {
                assert!(matches!(
                    p.metadata["bailingmoe2.expert_group_count"],
                    Value::U32(3)
                ));
                assert!(matches!(
                    p.metadata["bailingmoe2.rope.dimension_count"],
                    Value::U32(4)
                ));
            }
            t.remove(&names[10]);
            assert!(plan(&c, &t).is_err());
        }
    }
}
