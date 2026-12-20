// SPDX-License-Identifier: MIT
// Copyright (c) 2026 desklemur-dev

//! Hybrid decoders. Metadata must describe the same layer schedule as the weights.
use crate::{
    experts::Inventory,
    model::{rotary, Plan, Transform, Weight},
    source::Tensor,
    Value,
};
use anyhow::{bail, ensure, Context, Result};
use serde_json::Value as Json;
use std::collections::BTreeMap;

pub const MODELS: &[(&str, &str, &str)] = &[
    ("Qwen3NextForCausalLM", "qwen3_next", "qwen3next"),
    ("Qwen3_5ForCausalLM", "qwen3_5_text", "qwen35"),
    ("Qwen3_5MoeForCausalLM", "qwen3_5_moe_text", "qwen35moe"),
    (
        "GraniteMoeHybridForCausalLM",
        "granitemoehybrid",
        "granitehybrid",
    ),
    ("BambaForCausalLM", "bamba", "granitehybrid"),
    ("JambaForCausalLM", "jamba", "jamba"),
    ("FalconH1ForCausalLM", "falcon_h1", "falcon-h1"),
    ("NemotronHForCausalLM", "nemotron_h", "nemotron_h"),
];

fn size(c: &Json, keys: &[&str], default: Option<usize>) -> Result<usize> {
    let mut parsed = None;
    for &key in keys {
        if !c[key].is_null() {
            let n = c[key]
                .as_u64()
                .filter(|&v| (1..=1 << 24).contains(&v))
                .with_context(|| format!("Invalid {key}"))? as usize;
            ensure!(
                parsed.is_none_or(|v| v == n),
                "Conflicting values for {keys:?}"
            );
            parsed = Some(n);
        }
    }
    parsed
        .or(default)
        .filter(|&v| v > 0)
        .with_context(|| format!("Missing {}", keys[0]))
}

struct Config {
    h: usize,
    layers: usize,
    dim: usize,
    heads: usize,
    kv: usize,
    arch: &'static str,
}
impl Config {
    fn read(c: &Json) -> Result<Self> {
        let arch = MODELS
            .iter()
            .find(|(_, kind, _)| c["model_type"] == *kind)
            .context("Unknown hybrid model")?
            .2;
        let h = size(c, &["hidden_size"], None)?;
        let inferred = if arch == "nemotron_h" {
            c["layers_block_type"]
                .as_array()
                .map(Vec::len)
                .or_else(|| c["hybrid_override_pattern"].as_str().map(str::len))
        } else {
            None
        };
        let layers = size(c, &["num_hidden_layers"], inferred)?;
        let heads = size(c, &["num_attention_heads"], None)?;
        let kv = size(c, &["num_key_value_heads"], None)?;
        let dim = size(c, &["head_dim", "attention_head_dim"], Some(h / heads))?;
        ensure!(
            h <= 65536
                && layers <= 512
                && heads <= 1024
                && heads.is_multiple_of(kv)
                && dim <= 2048
                && dim.is_multiple_of(2),
            "Unsupported hybrid dimensions"
        );
        ensure!(
            c["llm_config"].is_null()
                && c["sliding_window"].is_null()
                && c["use_sliding_window"] != true
                && c["attention_bias"] != true
                && c["mlp_bias"] != true,
            "Unsupported nested model, sliding window or bias"
        );
        Ok(Self {
            h,
            layers,
            dim,
            heads,
            kv,
            arch,
        })
    }
    fn put(&self, p: &mut Plan, fields: &[(&str, usize)]) {
        for (k, n) in fields {
            p.metadata
                .insert(format!("{}.{k}", self.arch), Value::U32(*n as u32));
        }
    }
    fn full(&self, inv: &mut Inventory, src: &str, dst: &str, gated: bool) -> Result<()> {
        let q = self.dim * self.heads;
        let kv = self.dim * self.kv;
        for (projection, gguf, rows, cols) in [
            ("q", "q", if gated { q * 2 } else { q }, self.h),
            ("k", "k", kv, self.h),
            ("v", "v", kv, self.h),
            ("o", "output", self.h, q),
        ] {
            let perm = match (self.arch, projection) {
                ("granitehybrid", "q") => Some(self.heads),
                ("granitehybrid", "k") => Some(self.kv),
                _ => None,
            };
            inv.add(
                &format!("{src}.{projection}_proj.weight"),
                &format!("{dst}.attn_{gguf}.weight"),
                &[rows, cols],
                perm,
                Transform::Identity,
            )?;
        }
        if gated {
            for axis in ["q", "k"] {
                inv.add(
                    &format!("{src}.{axis}_norm.weight"),
                    &format!("{dst}.attn_{axis}_norm.weight"),
                    &[self.dim],
                    None,
                    Transform::Add(1.),
                )?;
            }
        }
        Ok(())
    }
}

pub fn plan(c: &Json, tensors: &BTreeMap<String, Tensor>) -> Result<Plan> {
    let cfg = Config::read(c)?;
    let Config {
        arch,
        h,
        layers,
        dim,
        heads,
        kv,
    } = cfg;
    let nemotron = arch == "nemotron_h";
    let mut inv = Inventory {
        pending: tensors.iter().map(|(n, t)| (n.as_str(), t)).collect(),
        weights: Vec::with_capacity(tensors.len()),
    };
    let declared = size(c, &["vocab_size"], None)?;
    let (embedding, norm) = if nemotron {
        if tensors.contains_key("backbone.embeddings.weight") {
            ("backbone.embeddings.weight", "backbone.norm_f.weight")
        } else {
            ("model.embeddings.weight", "model.norm_f.weight")
        }
    } else if c["model_type"] == "bamba" || matches!(arch, "jamba" | "falcon-h1") {
        ("model.embed_tokens.weight", "model.final_layernorm.weight")
    } else {
        ("model.embed_tokens.weight", "model.norm.weight")
    };
    let vocab = tensors
        .get(embedding)
        .and_then(|t| t.shape.first())
        .copied()
        .context("Missing hybrid embeddings")?;
    ensure!(
        vocab <= 1 << 20
            && (vocab == declared || nemotron && vocab == declared.next_multiple_of(8)),
        "Unexpected embedding rows"
    );
    if arch == "falcon-h1" {
        inv.add(
            embedding,
            "token_embd.weight",
            &[vocab, h],
            None,
            Transform::Scale(mult(c, "embedding_multiplier")?),
        )?;
    } else {
        inv.plain(embedding, "token_embd.weight", &[vocab, h])?;
    }
    inv.add(
        norm,
        "output_norm.weight",
        &[h],
        None,
        if arch.starts_with("qwen") {
            Transform::Add(1.)
        } else {
            Transform::Identity
        },
    )?;
    if arch == "falcon-h1" {
        let output = if tensors.contains_key("lm_head.weight") || c["tie_word_embeddings"] != true {
            "lm_head.weight"
        } else {
            embedding
        };
        if output != embedding {
            inv.check(output, &[vocab, h])?;
        }
        inv.weights.push(Weight {
            src: output.into(),
            dst: "output.weight".into(),
            permute_heads: None,
            transform: Transform::Scale(mult(c, "lm_head_multiplier")?),
        });
    } else if tensors.contains_key("lm_head.weight") || c["tie_word_embeddings"] != true {
        inv.plain("lm_head.weight", "output.weight", &[vocab, h])?;
    }
    let mut p = Plan {
        arch: arch.into(),
        vocab,
        metadata: BTreeMap::from([("general.architecture".into(), Value::Str(arch.into()))]),
        tensors: Vec::new(),
        rope_freqs: None,
        longrope: None,
    };
    let ctx = size(c, &["max_position_embeddings"], nemotron.then_some(1 << 20))?;
    cfg.put(
        &mut p,
        &[
            ("vocab_size", vocab),
            ("embedding_length", h),
            ("block_count", layers),
            ("context_length", ctx),
            ("attention.head_count", heads),
            ("attention.head_count_kv", kv),
            ("attention.key_length", dim),
            ("attention.value_length", dim),
        ],
    );
    let eps = ["rms_norm_eps", "layer_norm_epsilon", "layer_norm_eps"]
        .into_iter()
        .find_map(|k| c[k].as_f64())
        .context("Missing normalization epsilon")? as f32;
    ensure!(eps.is_finite() && eps > 0., "Invalid normalization epsilon");
    p.metadata.insert(
        format!("{arch}.attention.layer_norm_rms_epsilon"),
        Value::F32(eps),
    );
    if nemotron {
        p.metadata.insert(
            format!("{arch}.attention.layer_norm_epsilon"),
            Value::F32(eps),
        );
        nemotron_plan(
            c,
            &cfg,
            &mut inv,
            &mut p,
            if embedding.starts_with("backbone.") {
                "backbone"
            } else {
                "model"
            },
        )?;
    } else if arch == "jamba" {
        jamba_plan(c, &cfg, &mut inv, &mut p)?;
    } else if arch == "falcon-h1" {
        falcon_plan(c, &cfg, &mut inv, &mut p)?;
    } else if arch == "granitehybrid" {
        granite_plan(c, &cfg, &mut inv, &mut p)?;
    } else {
        qwen_plan(c, &cfg, &mut inv, &mut p)?;
    }
    if let Some(n) = inv.pending.keys().next() {
        bail!("Unexpected {arch} tensor {n}");
    }
    p.tensors = inv.weights;
    Ok(p)
}

struct Linear {
    next: bool,
    groups: usize,
    heads: usize,
    width: usize,
    kernel: usize,
}
impl Linear {
    fn read(c: &Json, cfg: &Config, p: &mut Plan) -> Result<Self> {
        let groups = size(c, &["linear_num_key_heads"], None)?;
        let heads = size(c, &["linear_num_value_heads"], None)?;
        let width = size(c, &["linear_key_head_dim"], None)?;
        let value_width = size(c, &["linear_value_head_dim"], None)?;
        let kernel = size(c, &["linear_conv_kernel_dim"], None)?;
        ensure!(
            heads <= 1024
                && width <= 1024
                && heads.is_multiple_of(groups)
                && heads * width <= 65536
                && width == value_width
                && (2..=16).contains(&kernel),
            "Unsupported linear attention dimensions"
        );
        cfg.put(
            p,
            &[
                ("ssm.conv_kernel", kernel),
                ("ssm.state_size", width),
                ("ssm.group_count", groups),
                ("ssm.time_step_rank", heads),
                ("ssm.inner_size", width * heads),
            ],
        );
        Ok(Self {
            next: cfg.arch == "qwen3next",
            groups,
            heads,
            width,
            kernel,
        })
    }
    // 3.5 repeats K heads in tiles. Use the same permutation on V, the
    // matching recurrent state, gate, filters, and input axis of the output.
    fn order(&self, prefix: usize, dim: usize) -> Vec<usize> {
        let mut order: Vec<_> = (0..prefix).collect();
        let ratio = self.heads / self.groups;
        for i in 0..self.heads {
            let head = if self.next {
                i
            } else {
                i % self.groups * ratio + i / self.groups
            };
            let start = prefix + head * dim;
            order.extend(start..start + dim);
        }
        order
    }
    // Next packs one [Q, K, V..., Z...] group for each key head.
    fn qkvz(&self) -> (Vec<usize>, Vec<usize>) {
        let d = self.width;
        let v = d * (self.heads / self.groups);
        let mut qkv = Vec::new();
        let mut z = Vec::new();
        for (offset, count) in [(0, d), (d, d), (2 * d, v), (2 * d + v, v)] {
            let part = if offset == 2 * d + v {
                &mut z
            } else {
                &mut qkv
            };
            for i in 0..self.groups {
                let start = i * (2 * d + 2 * v) + offset;
                part.extend(start..start + count);
            }
        }
        (qkv, z)
    }
    fn layer(&self, inv: &mut Inventory, src: &str, dst: &str, h: usize) -> Result<()> {
        use Transform::*;
        let n = self.heads;
        let v = n * self.width;
        let qk = 2 * self.groups * self.width;
        let channels = qk + v;
        let tensor = |name: &str| format!("{src}.linear_attn.{name}");
        if self.next {
            let fused = tensor("in_proj_qkvz.weight");
            inv.check(&fused, &[channels + v, h])?;
            let (qkv, z) = self.qkvz();
            for (key, rows) in [("attn_qkv", qkv), ("attn_gate", z)] {
                inv.weights.push(Weight {
                    src: fused.clone(),
                    dst: format!("{dst}.{key}.weight"),
                    permute_heads: None,
                    transform: SelectRows(rows),
                });
            }
            inv.plain(
                &tensor("in_proj_ba.weight"),
                &format!("{dst}.ssm_ba.weight"),
                &[n * 2, h],
            )?;
        } else {
            for (key, out, rows, prefix, dim) in [
                ("qkv", "attn_qkv", channels, qk, self.width),
                ("z", "attn_gate", v, 0, self.width),
                ("b", "ssm_beta", n, 0, 1),
                ("a", "ssm_alpha", n, 0, 1),
            ] {
                inv.add(
                    &tensor(&format!("in_proj_{key}.weight")),
                    &format!("{dst}.{out}.weight"),
                    &[rows, h],
                    None,
                    Rows(self.order(prefix, dim)),
                )?;
            }
        }
        inv.add(
            &tensor("A_log"),
            &format!("{dst}.ssm_a"),
            &[n],
            None,
            StateLog(self.order(0, 1)),
        )?;
        inv.add(
            &tensor("dt_bias"),
            &format!("{dst}.ssm_dt.bias"),
            &[n],
            None,
            Rows(self.order(0, 1)),
        )?;
        inv.add(
            &tensor("conv1d.weight"),
            &format!("{dst}.ssm_conv1d.weight"),
            &[channels, 1, self.kernel],
            None,
            Rows(self.order(qk, self.width)),
        )?;
        inv.plain(
            &tensor("norm.weight"),
            &format!("{dst}.ssm_norm.weight"),
            &[self.width],
        )?;
        inv.add(
            &tensor("out_proj.weight"),
            &format!("{dst}.ssm_out.weight"),
            &[h, v],
            None,
            if self.next || self.groups == self.heads {
                Identity
            } else {
                Columns(self.order(0, self.width))
            },
        )?;
        Ok(())
    }
}

fn qwen_rotary(c: &Json, cfg: &Config, p: &mut Plan) -> Result<()> {
    let mut raw = c.clone();
    let mut params = if c["rope_parameters"].is_null() {
        c["rope_scaling"].clone()
    } else {
        ensure!(
            c["rope_scaling"].is_null() || c["rope_scaling"] == c["rope_parameters"],
            "Conflicting RoPE parameters"
        );
        c["rope_parameters"].clone()
    };
    let mut factor = None;
    for v in [
        &params["partial_rotary_factor"],
        &c["partial_rotary_factor"],
    ] {
        if !v.is_null() {
            let n = v.as_f64().context("Invalid rotary fraction")?;
            ensure!(factor.is_none_or(|x| x == n), "Conflicting rotary fraction");
            factor = Some(n);
        }
    }
    let d = cfg.dim as f64 * factor.unwrap_or(0.25);
    ensure!(
        d >= 2. && d <= cfg.dim as f64 && d % 2. == 0.,
        "Invalid partial rotary dimensions"
    );
    if cfg.arch != "qwen3next" {
        ensure!(
            params["mrope_interleaved"] != false,
            "Expected interleaved MRoPE"
        );
        let mut sections: Vec<u32> = if params["mrope_section"].is_null() {
            vec![11, 11, 10]
        } else {
            serde_json::from_value(params["mrope_section"].clone())?
        };
        if sections.len() == 3 {
            sections.push(0);
        }
        ensure!(
            sections.len() == 4
                && sections[3] == 0
                && sections.iter().map(|&n| n as u64).sum::<u64>() == d as u64 / 2,
            "Invalid MRoPE sections"
        );
        p.metadata.insert(
            format!("{}.rope.dimension_sections", cfg.arch),
            Value::U32s(sections),
        );
        if let Some(map) = params.as_object_mut() {
            map.remove("mrope_section");
        }
    }
    if let Some(map) = params.as_object_mut() {
        map.remove("partial_rotary_factor");
    }
    raw["rope_parameters"] = params;
    raw["rope_scaling"] = Json::Null;
    raw["partial_rotary_factor"] = Json::Null;
    cfg.put(p, &[("rope.dimension_count", d as usize)]);
    p.rope_freqs = rotary(&raw, cfg.arch, d as u32, &mut p.metadata)?;
    Ok(())
}

fn qwen_plan(c: &Json, cfg: &Config, inv: &mut Inventory, p: &mut Plan) -> Result<()> {
    let Config {
        h, layers, arch, ..
    } = *cfg;
    ensure!(
        (c["hidden_act"].is_null() || c["hidden_act"] == "silu")
            && (c["decoder_sparse_step"].is_null() || c["decoder_sparse_step"] == 1)
            && (c["mlp_only_layers"].is_null()
                || c["mlp_only_layers"].as_array().is_some_and(Vec::is_empty)),
        "Unsupported hybrid MLP schedule or activation"
    );
    let linear = Linear::read(c, cfg, p)?;
    qwen_rotary(c, cfg, p)?;
    let interval = size(c, &["full_attention_interval"], Some(4))?;
    let mut recurrent = if c["layer_types"].is_null() {
        (1..=layers).map(|i| i % interval != 0).collect::<Vec<_>>()
    } else {
        let types = c["layer_types"].as_array().context("Invalid layer_types")?;
        ensure!(types.len() == layers, "Invalid layer_types length");
        types
            .iter()
            .map(|v| match v.as_str() {
                Some("linear_attention") => Ok(true),
                Some("full_attention") => Ok(false),
                _ => bail!("Unknown hybrid layer {v}"),
            })
            .collect::<Result<Vec<_>>>()?
    };
    ensure!(
        recurrent.contains(&false) && recurrent.contains(&true),
        "Expected both linear and full attention layers"
    );
    let mtp = ["mtp", "model.mtp"].into_iter().find(|prefix| {
        inv.pending
            .contains_key(format!("{prefix}.fc.weight").as_str())
    });
    if let Some(prefix) = mtp {
        ensure!(
            c["mtp_num_hidden_layers"].is_null() || c["mtp_num_hidden_layers"] == 1,
            "Expected a single MTP layer"
        );
        recurrent.push(false);
        cfg.put(
            p,
            &[("block_count", layers + 1), ("nextn_predict_layers", 1)],
        );
        inv.plain(
            &format!("{prefix}.fc.weight"),
            &format!("blk.{layers}.nextn.eh_proj.weight"),
            &[h, h * 2],
        )?;
        for (from, to) in [
            ("pre_fc_norm_embedding", "enorm"),
            ("pre_fc_norm_hidden", "hnorm"),
            ("norm", "shared_head_norm"),
        ] {
            inv.add(
                &format!("{prefix}.{from}.weight"),
                &format!("blk.{layers}.nextn.{to}.weight"),
                &[h],
                None,
                Transform::Add(1.),
            )?;
        }
    } else {
        ensure!(
            c["mtp_num_hidden_layers"].is_null() || c["mtp_num_hidden_layers"] == 0,
            "Missing MTP tensors"
        );
    }
    let moe = arch != "qwen35";
    ensure!(
        moe || c["num_experts"].is_null() && c["num_local_experts"].is_null(),
        "Unexpected experts in dense Qwen"
    );
    let (n, exp, shared) = if moe {
        let n = size(c, &["num_experts", "num_local_experts"], None)?;
        let used = size(c, &["num_experts_per_tok"], None)?;
        let exp = size(c, &["moe_intermediate_size"], None)?;
        let shared = size(c, &["shared_expert_intermediate_size"], None)?;
        ensure!(
            used <= n
                && (2..=512).contains(&n)
                && c["norm_topk_prob"] != false
                && (c["routed_scaling_factor"].is_null()
                    || c["routed_scaling_factor"].as_f64() == Some(1.)),
            "Unsupported expert routing"
        );
        cfg.put(
            p,
            &[
                ("expert_count", n),
                ("expert_used_count", used),
                ("expert_feed_forward_length", exp),
                ("expert_shared_feed_forward_length", shared),
            ],
        );
        (n, exp, shared)
    } else {
        (0, 0, 0)
    };
    let ff = size(c, &["intermediate_size"], moe.then_some(shared))?;
    cfg.put(
        p,
        &[
            ("feed_forward_length", ff),
            ("full_attention_interval", interval),
        ],
    );
    for (i, &ssm) in recurrent.iter().enumerate() {
        let src = if i == layers {
            format!("{}.layers.0", mtp.context("Missing MTP")?)
        } else {
            format!("model.layers.{i}")
        };
        let dst = format!("blk.{i}");
        for (key, target) in [
            ("input_layernorm", "attn_norm"),
            ("post_attention_layernorm", "post_attention_norm"),
        ] {
            inv.add(
                &format!("{src}.{key}.weight"),
                &format!("{dst}.{target}.weight"),
                &[h],
                None,
                Transform::Add(1.),
            )?;
        }
        if ssm {
            linear.layer(inv, &src, &dst, h)?;
        } else {
            cfg.full(inv, &format!("{src}.self_attn"), &dst, true)?;
        }
        let mlp = format!("{src}.mlp");
        if moe {
            inv.add(
                &format!("{mlp}.gate.weight"),
                &format!("{dst}.ffn_gate_inp.weight"),
                &[n, h],
                None,
                Transform::F32,
            )?;
            inv.routed(&mlp, &dst, n, exp, h)?;
            inv.add(
                &format!("{mlp}.shared_expert_gate.weight"),
                &format!("{dst}.ffn_gate_inp_shexp.weight"),
                &[1, h],
                None,
                Transform::Squeeze,
            )?;
            inv.mlp(&format!("{mlp}.shared_expert"), &dst, "_shexp", shared, h)?;
        } else {
            inv.mlp(&mlp, &dst, "", ff, h)?;
        }
    }
    p.metadata.insert(
        format!("{arch}.attention.recurrent_layers"),
        Value::Bools(recurrent),
    );
    Ok(())
}

struct Mixer {
    heads: usize,
    groups: usize,
    inner: usize,
    kernel: usize,
    channels: usize,
    norm: bool,
}
impl Mixer {
    fn read(c: &Json, cfg: &Config, p: &mut Plan) -> Result<Self> {
        let heads = size(c, &["mamba_num_heads", "mamba_n_heads", "num_heads"], None)?;
        let groups = size(c, &["n_groups", "mamba_n_groups", "mamba_num_groups"], None)?;
        let kernel = size(
            c,
            &["conv_kernel", "mamba_d_conv", "mamba_conv_kernel"],
            None,
        )?;
        let state = size(
            c,
            &["ssm_state_size", "mamba_d_state", "mamba_state_size"],
            None,
        )?;
        ensure!(
            groups <= heads
                && heads <= 4096
                && heads.is_multiple_of(groups)
                && (2..=1024).contains(&kernel)
                && state <= 4096,
            "Unsupported Mamba groups or state size"
        );
        let inner = if cfg.arch == "nemotron_h" {
            heads
                .checked_mul(size(c, &["mamba_head_dim", "mamba_d_head"], None)?)
                .context("Mamba width overflow")?
        } else if cfg.arch == "falcon-h1" {
            size(
                c,
                &["mamba_d_ssm"],
                Some(
                    cfg.h
                        .checked_mul(size(c, &["mamba_expand"], Some(2))?)
                        .context("Mamba width overflow")?,
                ),
            )?
        } else {
            ensure!(
                size(c, &["mamba_expand"], Some(2))? == 2,
                "Only 2x Granite expansion is supported"
            );
            cfg.h * 2
        };
        ensure!(
            inner <= 1 << 20 && inner.is_multiple_of(heads),
            "Invalid Mamba inner size"
        );
        for key in ["mamba_d_head", "mamba_head_dim"] {
            ensure!(
                c[key].is_null()
                    || c[key] == "auto"
                    || c[key].as_u64() == Some((inner / heads) as u64),
                "Inconsistent Mamba head dimension"
            );
        }
        ensure!(
            c["mamba_proj_bias"] != true
                && (c["mamba_hidden_act"].is_null() || c["mamba_hidden_act"] == "silu"),
            "Unsupported Mamba bias or activation"
        );
        if !c["time_step_limit"].is_null() {
            let bounds = c["time_step_limit"]
                .as_array()
                .context("Invalid Mamba time step limit")?;
            ensure!(
                bounds.len() == 2
                    && bounds[0].as_f64() == Some(0.)
                    && (bounds[1].is_null() || bounds[1] == "Infinity"),
                "Clipped step sizes unsupported"
            );
        }
        cfg.put(
            p,
            &[
                ("ssm.state_size", state),
                ("ssm.inner_size", inner),
                ("ssm.time_step_rank", heads),
                ("ssm.group_count", groups),
                ("ssm.conv_kernel", kernel),
            ],
        );
        let channels = inner + 2 * state * groups;
        Ok(Self {
            heads,
            groups,
            inner,
            kernel,
            channels,
            norm: cfg.arch != "falcon-h1" || c["mamba_rms_norm"] == true,
        })
    }
    fn layer(&self, inv: &mut Inventory, src: &str, dst: &str, h: usize) -> Result<()> {
        use Transform::*;
        let Self {
            inner,
            heads,
            groups,
            kernel,
            channels,
            norm,
        } = *self;
        let input = inner + channels + heads;
        for (name, out, shape, t) in [
            ("in_proj.weight", "in.weight", vec![input, h], Identity),
            (
                "conv1d.weight",
                "conv1d.weight",
                vec![channels, 1, kernel],
                ReshapeF32(vec![channels, kernel]),
            ),
            ("A_log", "a", vec![heads], NegExp),
            ("D", "d", vec![heads], ReshapeF32(vec![heads, 1])),
            ("dt_bias", "dt.bias", vec![heads], Identity),
            (
                "norm.weight",
                "norm.weight",
                vec![inner],
                ReshapeF32(vec![groups, inner / groups]),
            ),
            ("out_proj.weight", "out.weight", vec![h, inner], Identity),
        ] {
            if !norm && name == "norm.weight" {
                continue;
            }
            inv.add(
                &format!("{src}.{name}"),
                &format!("{dst}.ssm_{out}"),
                &shape,
                None,
                t,
            )?;
        }
        let bias = format!("{src}.conv1d.bias");
        if inv.pending.contains_key(bias.as_str()) {
            inv.plain(&bias, &format!("{dst}.ssm_conv1d.bias"), &[channels])?;
        }
        Ok(())
    }
}

fn nemotron_plan(
    c: &Json,
    cfg: &Config,
    inv: &mut Inventory,
    p: &mut Plan,
    prefix: &str,
) -> Result<()> {
    let Config {
        h,
        layers,
        arch,
        kv,
        ..
    } = *cfg;
    ensure!(
        [
            "num_experts_per_tok",
            "num_experts",
            "n_routed_experts",
            "moe_intermediate_size"
        ]
        .iter()
        .all(|k| c[*k].is_null())
            && (c["mlp_hidden_act"].is_null() || c["mlp_hidden_act"] == "relu2"),
        "Expected a dense Nemotron-H decoder with squared ReLU"
    );
    let pattern = if let Some(s) = c["hybrid_override_pattern"].as_str() {
        s.to_string()
    } else {
        c["layers_block_type"]
            .as_array()
            .context("Missing Nemotron-H layer pattern")?
            .iter()
            .map(|v| match v.as_str() {
                Some("mamba" | "linear_attention") => Ok('M'),
                Some("attention" | "full_attention") => Ok('*'),
                Some("mlp") => Ok('-'),
                _ => bail!("Unsupported Nemotron-H layer {v}"),
            })
            .collect::<Result<String>>()?
    };
    ensure!(
        pattern.len() == layers
            && pattern.contains('M')
            && pattern.contains('*')
            && pattern.contains('-'),
        "Invalid Nemotron-H block schedule"
    );
    let ff = size(c, &["intermediate_size", "n_inner", "hidden_dim"], None)?;
    let m = Mixer::read(c, cfg, p)?;
    let mut keys = Vec::new();
    let mut widths = Vec::new();
    for (i, kind) in pattern.chars().enumerate() {
        let block = format!("{prefix}.layers.{i}");
        let src = format!("{block}.mixer");
        let dst = format!("blk.{i}");
        inv.plain(
            &format!("{block}.norm.weight"),
            &format!("{dst}.attn_norm.weight"),
            &[h],
        )?;
        keys.push(if kind == '*' { kv as u32 } else { 0 });
        widths.push(if kind == '-' { ff as u32 } else { 0 });
        match kind {
            'M' => m.layer(inv, &src, &dst, h)?,
            '*' => cfg.full(inv, &src, &dst, false)?,
            '-' => {
                inv.plain(
                    &format!("{src}.up_proj.weight"),
                    &format!("{dst}.ffn_up.weight"),
                    &[ff, h],
                )?;
                inv.plain(
                    &format!("{src}.down_proj.weight"),
                    &format!("{dst}.ffn_down.weight"),
                    &[h, ff],
                )?;
            }
            _ => bail!("Unknown Nemotron-H block {kind}"),
        }
    }
    p.metadata
        .insert(format!("{arch}.feed_forward_length"), Value::U32s(widths));
    p.metadata
        .insert(format!("{arch}.attention.head_count_kv"), Value::U32s(keys));
    Ok(())
}

fn attention_mask(c: &Json, layers: usize) -> Result<Vec<bool>> {
    if let Some(types) = c["layer_types"].as_array() {
        ensure!(types.len() == layers, "Invalid hybrid schedule length");
        return types
            .iter()
            .map(|kind| match kind.as_str() {
                Some("attention" | "full_attention") => Ok(true),
                Some("mamba" | "linear_attention") => Ok(false),
                _ => bail!("Unsupported hybrid block {kind}"),
            })
            .collect();
    }
    let mut mask = vec![false; layers];
    if let Some(indices) = c["attn_layer_indices"].as_array().filter(|a| !a.is_empty()) {
        for i in indices {
            let n = i
                .as_u64()
                .filter(|&v| v < layers as u64)
                .context("Invalid attention layer index")? as usize;
            ensure!(!mask[n], "Duplicate attention layer index");
            mask[n] = true;
        }
    } else {
        let period = size(c, &["attn_layer_period"], None)?;
        let start = c["attn_layer_offset"]
            .as_u64()
            .filter(|&n| n < period as u64)
            .context("Invalid attention layer offset")? as usize;
        for i in (start..layers).step_by(period) {
            mask[i] = true;
        }
    }
    Ok(mask)
}

fn granite_plan(c: &Json, cfg: &Config, inv: &mut Inventory, p: &mut Plan) -> Result<()> {
    let Config {
        h,
        layers,
        dim,
        arch,
        kv,
        ..
    } = *cfg;
    let bamba = c["model_type"] == "bamba";
    let attention = attention_mask(c, layers)?;
    ensure!(
        attention.contains(&false)
            && attention.contains(&true)
            && (c["hidden_act"].is_null() || c["hidden_act"] == "silu"),
        "Expected SiLU with both attention and Mamba blocks"
    );
    let m = Mixer::read(c, cfg, p)?;
    let experts = if c["num_local_experts"].is_null() || c["num_local_experts"] == 0 {
        0
    } else {
        size(c, &["num_local_experts"], None)?
    };
    let shared = if bamba || c["shared_intermediate_size"] == 0 {
        0
    } else {
        size(c, &["shared_intermediate_size"], None)?
    };
    let ff = if !bamba && experts == 0 {
        shared
    } else {
        size(c, &["intermediate_size"], None)?
    };
    ensure!(ff > 0, "Missing Granite MLP");
    if experts > 0 {
        let used = size(c, &["num_experts_per_tok", "num_experts_per_token"], None)?;
        ensure!(
            !bamba && used <= experts && (2..=512).contains(&experts),
            "Invalid Granite expert routing"
        );
        cfg.put(
            p,
            &[
                ("expert_count", experts),
                ("expert_used_count", used),
                ("expert_shared_feed_forward_length", shared),
            ],
        );
    }
    for (key, dst) in [
        ("attention_multiplier", "attention.scale"),
        ("embedding_multiplier", "embedding_scale"),
        ("residual_multiplier", "residual_scale"),
        ("logits_scaling", "logit_scale"),
    ] {
        if !c[key].is_null() {
            let scale = c[key].as_f64().context("Invalid Granite scaling")? as f32;
            ensure!(scale.is_finite() && scale > 0., "Invalid Granite scaling");
            p.metadata
                .insert(format!("{arch}.{dst}"), Value::F32(scale));
        } else if !bamba && key == "attention_multiplier" {
            // Granite defaults to unscaled attention. The runtime uses
            // 1/sqrt(head_dim) when the scale is absent.
            p.metadata.insert(format!("{arch}.{dst}"), Value::F32(1.));
        }
    }
    cfg.put(
        p,
        &[("feed_forward_length", ff), ("rope.dimension_count", dim)],
    );
    p.metadata.insert(
        format!("{arch}.attention.head_count_kv"),
        Value::U32s(
            attention
                .iter()
                .map(|&on| if on { kv as u32 } else { 0 })
                .collect(),
        ),
    );
    p.metadata
        .insert(format!("{arch}.rope.scaling.finetuned"), Value::Bool(bamba));
    if bamba {
        p.rope_freqs = rotary(c, arch, dim as u32, &mut p.metadata)?;
    } else {
        ensure!(
            c["position_embedding_type"].is_null() || c["position_embedding_type"] == "none",
            "Expected Granite hybrid without position embeddings"
        );
    }
    for (i, attn) in attention.into_iter().enumerate() {
        let src = format!("model.layers.{i}");
        let dst = format!("blk.{i}");
        let ffn_norm = if bamba {
            "pre_ff_layernorm"
        } else {
            "post_attention_layernorm"
        };
        inv.plain(
            &format!("{src}.input_layernorm.weight"),
            &format!("{dst}.attn_norm.weight"),
            &[h],
        )?;
        inv.plain(
            &format!("{src}.{ffn_norm}.weight"),
            &format!("{dst}.ffn_norm.weight"),
            &[h],
        )?;
        if attn {
            cfg.full(inv, &format!("{src}.self_attn"), &dst, false)?;
        } else {
            m.layer(inv, &format!("{src}.mamba"), &dst, h)?;
        }
        if bamba {
            inv.mlp(&format!("{src}.feed_forward"), &dst, "", ff, h)?;
            continue;
        }
        if experts > 0 {
            let moe = format!("{src}.block_sparse_moe");
            let router = if inv
                .pending
                .contains_key(format!("{moe}.router.layer.weight").as_str())
            {
                "router.layer"
            } else {
                "router"
            };
            inv.add(
                &format!("{moe}.{router}.weight"),
                &format!("{dst}.ffn_gate_inp.weight"),
                &[experts, h],
                None,
                Transform::F32,
            )?;
            inv.routed(&moe, &dst, experts, ff, h)?;
        }
        if shared > 0 {
            let packed = format!("{src}.shared_mlp.input_linear.weight");
            inv.check(&packed, &[2 * shared, h])?;
            let suffix = if experts > 0 { "_shexp" } else { "" };
            for (half, name) in ["gate", "up"].iter().enumerate() {
                inv.weights.push(Weight {
                    src: packed.clone(),
                    dst: format!("{dst}.ffn_{name}{suffix}.weight"),
                    permute_heads: None,
                    transform: Transform::ExpertHalf(half),
                });
            }
            inv.plain(
                &format!("{src}.shared_mlp.output_linear.weight"),
                &format!("{dst}.ffn_down{suffix}.weight"),
                &[h, shared],
            )?;
        }
    }
    Ok(())
}

fn jamba_plan(c: &Json, cfg: &Config, inv: &mut Inventory, p: &mut Plan) -> Result<()> {
    use Transform::*;
    let Config {
        arch,
        h,
        layers,
        dim,
        heads,
        kv,
    } = *cfg;
    let mask = attention_mask(c, layers)?;
    let n = size(c, &["num_experts", "num_local_experts"], None)?;
    let used = size(c, &["num_experts_per_tok", "num_experts_per_token"], None)?;
    let period = size(c, &["expert_layer_period"], None)?;
    let start = c["expert_layer_offset"]
        .as_u64()
        .filter(|&n| n < period as u64)
        .context("Invalid Jamba expert offset")? as usize;
    let ff = size(c, &["intermediate_size"], None)?;
    let state = size(c, &["mamba_d_state"], Some(16))?;
    let kernel = size(c, &["mamba_d_conv"], Some(4))?;
    let auto = h.div_ceil(16);
    let rank = if c["mamba_dt_rank"] == "auto" {
        auto
    } else {
        size(c, &["mamba_dt_rank"], Some(auto))?
    };
    ensure!(
        size(c, &["mamba_expand"], Some(2))? == 2
            && dim * heads == h
            && (2..=512).contains(&n)
            && used <= n
            && start < layers
            && (2..=1024).contains(&kernel)
            && state <= 4096
            && rank <= 65536
            && c["mamba_conv_bias"] != false
            && c["mamba_proj_bias"] != true
            && mask.contains(&false)
            && mask.contains(&true)
            && (c["hidden_act"].is_null() || c["hidden_act"] == "silu"),
        "Unsupported Jamba layout"
    );
    let inner = 2 * h;
    cfg.put(
        p,
        &[
            ("feed_forward_length", ff),
            ("expert_count", n),
            ("expert_used_count", used),
            ("ssm.inner_size", inner),
            ("ssm.conv_kernel", kernel),
            ("ssm.state_size", state),
            ("ssm.time_step_rank", rank),
        ],
    );
    p.metadata.insert(
        format!("{arch}.attention.head_count_kv"),
        Value::U32s(
            mask.iter()
                .map(|&attn| if attn { kv as u32 } else { 0 })
                .collect(),
        ),
    );
    for (i, attn) in mask.into_iter().enumerate() {
        let src = format!("model.layers.{i}");
        let dst = format!("blk.{i}");
        inv.plain(
            &format!("{src}.input_layernorm.weight"),
            &format!("{dst}.attn_norm.weight"),
            &[h],
        )?;
        inv.plain(
            &format!("{src}.pre_ff_layernorm.weight"),
            &format!("{dst}.ffn_norm.weight"),
            &[h],
        )?;
        if attn {
            cfg.full(inv, &format!("{src}.self_attn"), &dst, false)?;
        } else {
            for (key, out, shape, t) in [
                ("in_proj.weight", "in.weight", vec![2 * inner, h], Identity),
                (
                    "conv1d.weight",
                    "conv1d.weight",
                    vec![inner, 1, kernel],
                    ReshapeF32(vec![inner, kernel]),
                ),
                ("conv1d.bias", "conv1d.bias", vec![inner], Identity),
                (
                    "x_proj.weight",
                    "x.weight",
                    vec![rank + 2 * state, inner],
                    Identity,
                ),
                (
                    "dt_layernorm.weight",
                    "dt_norm.weight",
                    vec![rank],
                    Identity,
                ),
                ("dt_proj.bias", "dt.bias", vec![inner], Identity),
                ("dt_proj.weight", "dt.weight", vec![inner, rank], Identity),
                ("b_layernorm.weight", "b_norm.weight", vec![state], Identity),
                ("c_layernorm.weight", "c_norm.weight", vec![state], Identity),
                ("A_log", "a", vec![inner, state], NegExp),
                ("D", "d", vec![inner], Identity),
                ("out_proj.weight", "out.weight", vec![h, inner], Identity),
            ] {
                let mut source = format!("{src}.mamba.{key}");
                if matches!(key, "b_layernorm.weight" | "c_layernorm.weight")
                    && !inv.pending.contains_key(source.as_str())
                {
                    source = format!(
                        "{src}.mamba.{}_layernorm.weight",
                        key[..1].to_ascii_uppercase()
                    );
                }
                inv.add(&source, &format!("{dst}.ssm_{out}"), &shape, None, t)?;
            }
        }
        let ff_src = if inv
            .pending
            .contains_key(format!("{src}.moe.router.weight").as_str())
            || inv
                .pending
                .contains_key(format!("{src}.moe.experts.0.up_proj.weight").as_str())
        {
            format!("{src}.moe")
        } else {
            format!("{src}.feed_forward")
        };
        if i % period == start {
            inv.add(
                &format!("{ff_src}.router.weight"),
                &format!("{dst}.ffn_gate_inp.weight"),
                &[n, h],
                None,
                F32,
            )?;
            inv.routed(&ff_src, &dst, n, ff, h)?;
        } else if inv
            .pending
            .contains_key(format!("{ff_src}.experts.0.up_proj.weight").as_str())
        {
            inv.mlp(&format!("{ff_src}.experts.0"), &dst, "", ff, h)?;
        } else {
            inv.mlp(&ff_src, &dst, "", ff, h)?;
        }
    }
    Ok(())
}

fn mult(c: &Json, key: &str) -> Result<f32> {
    if c[key].is_null() {
        return Ok(1.);
    }
    let n = c[key].as_f64().with_context(|| format!("Invalid {key}"))? as f32;
    ensure!(n.is_finite(), "Invalid {key}");
    Ok(n)
}

fn falcon_plan(c: &Json, cfg: &Config, inv: &mut Inventory, p: &mut Plan) -> Result<()> {
    use Transform::*;
    let Config {
        h,
        layers,
        arch,
        heads,
        dim,
        kv,
    } = *cfg;
    let mixer = Mixer::read(c, cfg, p)?;
    ensure!(
        (!mixer.norm || c["mamba_norm_before_gate"] == false)
            && c["projectors_bias"] != true
            && (c["hidden_act"].is_null() || c["hidden_act"] == "silu"),
        "Unsupported Falcon-H1 gate, activation or bias"
    );
    let ff = size(c, &["intermediate_size"], None)?;
    cfg.put(
        p,
        &[("feed_forward_length", ff), ("rope.dimension_count", dim)],
    );
    p.rope_freqs = rotary(c, arch, dim as u32, &mut p.metadata)?;
    ensure!(
        p.rope_freqs.is_none(),
        "Unsupported Falcon-H1 rotary factors"
    );
    let attn_in = mult(c, "attention_in_multiplier")?;
    let attn_out = mult(c, "attention_out_multiplier")?;
    let key = attn_in * mult(c, "key_multiplier")?;
    let ssm_in = mult(c, "ssm_in_multiplier")?;
    let ssm_out = mult(c, "ssm_out_multiplier")?;
    let mlp: [f32; 2] =
        serde_json::from_value::<Option<_>>(c["mlp_multipliers"].clone())?.unwrap_or([1.; 2]);
    let ssm: [f32; 5] =
        serde_json::from_value::<Option<_>>(c["ssm_multipliers"].clone())?.unwrap_or([1.; 5]);
    // HF scales the five Z, X, B, C and delta slices independently.
    let state_rows = (mixer.channels - mixer.inner) / 2;
    let splits = [
        mixer.inner,
        mixer.inner,
        state_rows,
        state_rows,
        mixer.heads,
    ];
    let groups: Vec<_> = splits
        .into_iter()
        .zip(ssm)
        .map(|(n, f)| (n, f * ssm_in))
        .collect();
    ensure!(
        groups.iter().all(|(_, f)| f.is_finite())
            && mlp.iter().all(|f| f.is_finite())
            && key.is_finite(),
        "Non-finite Falcon-H1 multiplier"
    );
    for i in 0..layers {
        let src = format!("model.layers.{i}");
        let dst = format!("blk.{i}");
        inv.plain(
            &format!("{src}.input_layernorm.weight"),
            &format!("{dst}.attn_norm.weight"),
            &[h],
        )?;
        inv.plain(
            &format!("{src}.pre_ff_layernorm.weight"),
            &format!("{dst}.ffn_norm"),
            &[h],
        )?;
        let first = inv.weights.len();
        mixer.layer(inv, &format!("{src}.mamba"), &dst, h)?;
        for weight in &mut inv.weights[first..] {
            if weight.src.ends_with(".in_proj.weight") {
                weight.transform = ScaleRows(groups.clone());
            }
            if weight.src.ends_with(".out_proj.weight") {
                weight.transform = Scale(ssm_out);
            }
        }
        for (input, output, rows, cols, scale) in [
            ("self_attn.q_proj", "attn_q", heads * dim, h, attn_in),
            ("self_attn.k_proj", "attn_k", kv * dim, h, key),
            ("self_attn.v_proj", "attn_v", kv * dim, h, attn_in),
            ("self_attn.o_proj", "attn_output", h, heads * dim, attn_out),
            ("feed_forward.gate_proj", "ffn_gate", ff, h, mlp[0]),
            ("feed_forward.up_proj", "ffn_up", ff, h, 1.),
            ("feed_forward.down_proj", "ffn_down", h, ff, mlp[1]),
        ] {
            inv.add(
                &format!("{src}.{input}.weight"),
                &format!("{dst}.{output}.weight"),
                &[rows, cols],
                None,
                Scale(scale),
            )?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::source::Dtype;
    use serde_json::json;

    fn tensor(shape: &[usize]) -> Tensor {
        Tensor {
            path: Default::default(),
            offset: 0,
            dtype: Dtype::F32,
            shape: shape.to_vec(),
        }
    }

    #[test]
    fn next_separates_each_head_before_concatenating_qkv() {
        let linear = Linear {
            next: true,
            groups: 2,
            heads: 4,
            width: 2,
            kernel: 4,
        };
        let (qkv, z) = linear.qkvz();
        assert_eq!(
            qkv,
            [0, 1, 12, 13, 2, 3, 14, 15, 4, 5, 6, 7, 16, 17, 18, 19]
        );
        assert_eq!(z, [8, 9, 10, 11, 20, 21, 22, 23]);
        assert_eq!(linear.order(0, 1), [0, 1, 2, 3]);
    }

    #[test]
    fn grouped_values_tile_by_key_head_without_disturbing_prefix() {
        let linear = Linear {
            next: false,
            groups: 2,
            heads: 6,
            width: 2,
            kernel: 4,
        };
        assert_eq!(linear.order(0, 1), [0, 3, 1, 4, 2, 5]);
        assert_eq!(
            linear.order(2, 2),
            [0, 1, 2, 3, 8, 9, 4, 5, 10, 11, 6, 7, 12, 13]
        );
    }

    #[test]
    fn schedules_validate_offsets_indices_and_names() {
        assert_eq!(
            attention_mask(&json!({"attn_layer_period":3,"attn_layer_offset":1}), 5).unwrap(),
            [false, true, false, false, true]
        );
        assert_eq!(
            attention_mask(&json!({"attn_layer_indices":[2,0]}), 3).unwrap(),
            [true, false, true]
        );
        assert!(attention_mask(&json!({"attn_layer_indices":[1,1]}), 3).is_err());
        assert!(
            attention_mask(&json!({"layer_types":["linear_attention","unexpected"]}), 2).is_err()
        );
        assert!(attention_mask(&json!({"attn_layer_period":1,"attn_layer_offset":1}), 3).is_err());
    }

    #[test]
    fn qwen35_metadata_and_weights_share_schedule() {
        let mut c = json!({"model_type":"qwen3_5_text","vocab_size":64,"tie_word_embeddings":true,
            "hidden_size":32,"intermediate_size":64,"num_attention_heads":2,"num_key_value_heads":1,
            "num_hidden_layers":2,"max_position_embeddings":512,"rms_norm_eps":1e-6,
            "linear_key_head_dim":8,"linear_value_head_dim":8,"linear_num_key_heads":2,"linear_num_value_heads":4,
            "linear_conv_kernel_dim":4, "rope_parameters":{"partial_rotary_factor":0.5,"mrope_section":[2,1,1]},
            "layer_types":["linear_attention","full_attention"]});
        let mut t = BTreeMap::from([
            ("model.embed_tokens.weight".into(), tensor(&[64, 32])),
            ("model.norm.weight".into(), tensor(&[32])),
        ]);
        for i in 0..2 {
            for (name, shape) in [
                ("input_layernorm.weight", vec![32]),
                ("post_attention_layernorm.weight", vec![32]),
                ("mlp.gate_proj.weight", vec![64, 32]),
                ("mlp.up_proj.weight", vec![64, 32]),
                ("mlp.down_proj.weight", vec![32, 64]),
            ] {
                t.insert(format!("model.layers.{i}.{name}"), tensor(&shape));
            }
        }
        for (name, shape) in [
            ("in_proj_qkv.weight", vec![64, 32]),
            ("in_proj_z.weight", vec![32, 32]),
            ("in_proj_a.weight", vec![4, 32]),
            ("in_proj_b.weight", vec![4, 32]),
            ("conv1d.weight", vec![64, 1, 4]),
            ("A_log", vec![4]),
            ("dt_bias", vec![4]),
            ("norm.weight", vec![8]),
            ("out_proj.weight", vec![32, 32]),
        ] {
            t.insert(format!("model.layers.0.linear_attn.{name}"), tensor(&shape));
        }
        for (name, shape) in [
            ("q_proj", vec![64, 32]),
            ("k_proj", vec![16, 32]),
            ("v_proj", vec![16, 32]),
            ("o_proj", vec![32, 32]),
            ("q_norm", vec![16]),
            ("k_norm", vec![16]),
        ] {
            t.insert(
                format!("model.layers.1.self_attn.{name}.weight"),
                tensor(&shape),
            );
        }
        let p = plan(&c, &t).unwrap();
        assert_eq!(p.tensors.len(), t.len());
        assert!(
            matches!(&p.metadata["qwen35.attention.recurrent_layers"],Value::Bools(mask) if mask==&[true,false])
        );
        assert!(
            matches!(&p.metadata["qwen35.rope.dimension_sections"],Value::U32s(v) if v==&[2,1,1,0])
        );
        let weight = |key: &str| &p.tensors.iter().find(|w| w.dst == key).unwrap().transform;
        assert!(matches!(weight("blk.0.ssm_a"),Transform::StateLog(v) if v==&[0,2,1,3]));
        assert!(matches!(weight("blk.0.ssm_out.weight"),Transform::Columns(v) if v[8]==16));
        assert!(matches!(
            weight("blk.0.ssm_norm.weight"),
            Transform::Identity
        ));
        assert!(matches!(
            weight("blk.1.attn_k_norm.weight"),
            Transform::Add(1.)
        ));
        c["layer_types"] = json!(["full_attention", "linear_attention"]);
        assert!(plan(&c, &t).is_err());
        c["layer_types"] = json!(["linear_attention", "full_attention"]);
        c["rope_parameters"]["mrope_section"] = json!([1, 1, 1]);
        assert!(plan(&c, &t).is_err());
        c["rope_parameters"]["mrope_section"] = json!([2, 1, 1]);
        t.remove("model.layers.0.linear_attn.dt_bias");
        assert!(plan(&c, &t).is_err());
    }

    #[test]
    fn nemotron_distinguishes_recurrence_mlp_and_attention() {
        let mut c = json!({"model_type":"nemotron_h","vocab_size":64,"tie_word_embeddings":true,
            "hidden_size":32,"intermediate_size":64,"num_attention_heads":2,"num_key_value_heads":1,
            "layer_norm_epsilon":1e-5,"hybrid_override_pattern":"M*-","mamba_num_heads":4,
            "mamba_head_dim":16,"n_groups":2,"conv_kernel":4,"ssm_state_size":8});
        let mut t = BTreeMap::from([
            ("backbone.embeddings.weight".into(), tensor(&[64, 32])),
            ("backbone.norm_f.weight".into(), tensor(&[32])),
        ]);
        for i in 0..3 {
            t.insert(format!("backbone.layers.{i}.norm.weight"), tensor(&[32]));
        }
        for (i, name, shape) in [
            (0, "in_proj.weight", vec![164, 32]),
            (0, "conv1d.weight", vec![96, 1, 4]),
            (0, "norm.weight", vec![64]),
            (0, "A_log", vec![4]),
            (0, "D", vec![4]),
            (0, "dt_bias", vec![4]),
            (0, "out_proj.weight", vec![32, 64]),
            (1, "q_proj.weight", vec![32, 32]),
            (1, "k_proj.weight", vec![16, 32]),
            (1, "v_proj.weight", vec![16, 32]),
            (1, "o_proj.weight", vec![32, 32]),
            (2, "up_proj.weight", vec![64, 32]),
            (2, "down_proj.weight", vec![32, 64]),
        ] {
            t.insert(format!("backbone.layers.{i}.mixer.{name}"), tensor(&shape));
        }
        let p = plan(&c, &t).unwrap();
        assert!(
            matches!(&p.metadata["nemotron_h.feed_forward_length"], Value::U32s(v) if v==&[0,0,64])
        );
        assert!(
            matches!(&p.metadata["nemotron_h.attention.head_count_kv"], Value::U32s(v) if v==&[0,1,0])
        );
        c["n_routed_experts"] = json!(8);
        assert!(plan(&c, &t).is_err());
        c["n_routed_experts"] = Json::Null;
        c["hybrid_override_pattern"] = json!("M*E");
        assert!(plan(&c, &t).is_err());
    }
}
