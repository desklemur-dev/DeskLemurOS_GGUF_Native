// SPDX-License-Identifier: MIT
// Copyright (c) 2026 desklemur-dev

//! DBRX packs all experts into rows. Cohere2 MoE uses parallel attention
//! and MLP blocks with a distinct feed-forward width for its dense prefix.
use crate::{
    experts::Inventory,
    model::{Plan, Transform},
    source::Tensor,
    Value,
};
use anyhow::{ensure, Context, Result};
use serde_json::Value as Json;
use std::collections::BTreeMap;

pub const MODELS: &[(&str, &str, &str)] = &[
    ("DbrxForCausalLM", "dbrx", "dbrx"),
    ("Cohere2MoeForCausalLM", "cohere2_moe", "cohere2moe"),
];

fn size(config: &Json, key: &str) -> Result<usize> {
    config[key]
        .as_u64()
        .filter(|v| (1..=u32::MAX as u64).contains(v))
        .map(|n| n as usize)
        .with_context(|| format!("Invalid {key}"))
}

fn positive(config: &Json, key: &str) -> Result<f32> {
    config[key]
        .as_f64()
        .map(|n| n as f32)
        .filter(|n| n.is_finite() && *n > 0.)
        .with_context(|| format!("Invalid {key}"))
}

pub fn plan(c: &Json, tensors: &BTreeMap<String, Tensor>) -> Result<Plan> {
    let db = c["model_type"] == "dbrx";
    let arch = if db { "dbrx" } else { "cohere2moe" };
    let attn = if db { &c["attn_config"] } else { c };
    let ffn = if db { &c["ffn_config"] } else { c };
    let vocab = size(c, "vocab_size")?;
    let layers = size(c, if db { "n_layers" } else { "num_hidden_layers" })?;
    let h = size(c, if db { "d_model" } else { "hidden_size" })?;
    let ctx = size(
        c,
        if db {
            "max_seq_len"
        } else {
            "max_position_embeddings"
        },
    )?;
    let heads = size(c, if db { "n_heads" } else { "num_attention_heads" })?;
    let kv = size(
        attn,
        if db {
            "kv_n_heads"
        } else {
            "num_key_value_heads"
        },
    )?;
    let dim = if db { h / heads } else { size(c, "head_dim")? };
    let n = size(ffn, if db { "moe_num_experts" } else { "num_experts" })?;
    let used = size(
        ffn,
        if db {
            "moe_top_k"
        } else {
            "num_experts_per_tok"
        },
    )?;
    let ff = size(
        ffn,
        if db {
            "ffn_hidden_size"
        } else {
            "intermediate_size"
        },
    )?;
    let dense_ff = if db || c["prefix_dense_intermediate_size"].is_null() {
        ff
    } else {
        size(c, "prefix_dense_intermediate_size")?
    };
    ensure!(
        layers <= 512
            && heads <= 1024
            && heads.is_multiple_of(kv)
            && dim > 0
            && dim.is_multiple_of(2)
            && (!db || h.is_multiple_of(heads))
            && n <= 1024
            && used <= n,
        "Unsupported attention or routing dimensions"
    );
    ensure!(
        c["rope_scaling"].is_null()
            && c["rope_parameters"].is_null()
            && c["attention_bias"] != true
            && (c["num_nextn_predict_layers"].is_null() || c["num_nextn_predict_layers"] == 0),
        "Unsupported RoPE, bias or MTP"
    );
    let q = dim.checked_mul(heads).context("Q width overflow")?;
    let k = dim.checked_mul(kv).context("K width overflow")?;
    let mut m = BTreeMap::from([("general.architecture".into(), Value::Str(arch.into()))]);
    for (name, v) in [
        ("vocab_size", vocab),
        ("embedding_length", h),
        ("context_length", ctx),
        ("block_count", layers),
        ("attention.head_count", heads),
        ("attention.head_count_kv", kv),
        ("attention.key_length", dim),
        ("attention.value_length", dim),
        ("rope.dimension_count", dim),
        ("expert_count", n),
        ("expert_used_count", used),
        ("feed_forward_length", dense_ff),
    ] {
        m.insert(format!("{arch}.{name}"), Value::U32(v as u32));
    }
    m.insert(
        format!("{arch}.rope.freq_base"),
        Value::F32(positive(attn, "rope_theta")?),
    );
    let mut dense = 0;
    if db {
        ensure!(
            c["tie_word_embeddings"] != true
                && (ffn["moe_normalize_expert_weights"].is_null()
                    || ffn["moe_normalize_expert_weights"].as_f64() == Some(1.))
                && (ffn["ffn_act_fn"].is_null() || ffn["ffn_act_fn"]["name"] == "silu"),
            "Unsupported DBRX routing, activation or tied output"
        );
        m.insert("dbrx.attention.layer_norm_epsilon".into(), Value::F32(1e-5));
        m.insert(
            "dbrx.attention.clamp_kqv".into(),
            Value::F32(positive(attn, "clip_qkv")?),
        );
    } else {
        ensure!(
            c["use_qk_norm"] != true
                && c["use_parallel_block"] != false
                && c["use_gated_activation"] != false
                && (c["hidden_act"].is_null() || c["hidden_act"] == "silu")
                && (c["expert_selection_fn"].is_null() || c["expert_selection_fn"] == "sigmoid")
                && (c["num_shared_experts"].is_null() || c["num_shared_experts"] == 0),
            "Unsupported Cohere2 MoE layout"
        );
        if !c["first_k_dense_replace"].is_null() {
            dense = usize::try_from(
                c["first_k_dense_replace"]
                    .as_u64()
                    .context("Invalid dense prefix")?,
            )?;
        }
        if !c["mlp_layer_types"].is_null() {
            let mlps = c["mlp_layer_types"]
                .as_array()
                .context("Invalid MLP types")?;
            dense = mlps.iter().take_while(|x| *x == "dense").count();
            ensure!(
                mlps.len() == layers && mlps[dense..].iter().all(|x| x == "sparse" || x == "moe"),
                "Unsupported MLP schedule"
            );
        }
        let types = c["layer_types"].as_array().context("Missing layer types")?;
        ensure!(
            dense < layers
                && types.len() == layers
                && types
                    .iter()
                    .all(|x| x == "sliding_attention" || x == "full_attention"),
            "Missing routed layers or invalid attention schedule"
        );
        let norm = if c["rms_norm_eps"].is_null() {
            ("layer_norm_epsilon", "layer_norm_eps")
        } else {
            ("layer_norm_rms_epsilon", "rms_norm_eps")
        };
        m.insert(
            format!("{arch}.attention.{}", norm.0),
            Value::F32(positive(c, norm.1)?),
        );
        m.insert(
            format!("{arch}.logit_scale"),
            Value::F32(positive(c, "logit_scale")?),
        );
        m.insert(
            format!("{arch}.expert_feed_forward_length"),
            Value::U32(ff as u32),
        );
        m.insert(
            format!("{arch}.leading_dense_block_count"),
            Value::U32(dense as u32),
        );
        m.insert(format!("{arch}.expert_gating_func"), Value::U32(2));
        m.insert(
            format!("{arch}.expert_weights_norm"),
            Value::Bool(c["norm_topk_prob"] == true),
        );
        m.insert(
            format!("{arch}.attention.sliding_window"),
            Value::U32(size(c, "sliding_window")? as u32),
        );
        m.insert(
            format!("{arch}.attention.sliding_window_pattern"),
            Value::Bools(types.iter().map(|x| x == "sliding_attention").collect()),
        );
    }
    let mut inv = Inventory {
        pending: tensors.iter().map(|(name, t)| (name.as_str(), t)).collect(),
        weights: Vec::new(),
    };
    inv.plain(
        if db {
            "transformer.wte.weight"
        } else {
            "model.embed_tokens.weight"
        },
        "token_embd.weight",
        &[vocab, h],
    )?;
    inv.plain(
        if db {
            "transformer.norm_f.weight"
        } else {
            "model.norm.weight"
        },
        "output_norm.weight",
        &[h],
    )?;
    if db || c["tie_word_embeddings"] == false || inv.pending.contains_key("lm_head.weight") {
        inv.plain("lm_head.weight", "output.weight", &[vocab, h])?;
    }
    for i in 0..layers {
        let dst = format!("blk.{i}");
        if db {
            let src = format!("transformer.blocks.{i}");
            let qkv = q
                .checked_add(k)
                .and_then(|v| v.checked_add(k))
                .context("QKV width overflow")?;
            for (name, target, shape) in [
                ("norm_attn_norm.norm_1", "attn_norm", vec![h]),
                ("norm_attn_norm.attn.Wqkv", "attn_qkv", vec![qkv, h]),
                ("norm_attn_norm.attn.out_proj", "attn_output", vec![h, q]),
                ("norm_attn_norm.norm_2", "attn_output_norm", vec![h]),
                ("ffn.router.layer", "ffn_gate_inp", vec![n, h]),
            ] {
                inv.plain(
                    &format!("{src}.{name}.weight"),
                    &format!("{dst}.{target}.weight"),
                    &shape,
                )?;
            }
            let rows = n.checked_mul(ff).context("DBRX expert rows overflow")?;
            for (name, target) in [("w1", "gate"), ("v1", "up"), ("w2", "down")] {
                inv.add(
                    &format!("{src}.ffn.experts.mlp.{name}"),
                    &format!("{dst}.ffn_{target}_exps.weight"),
                    &[rows, h],
                    None,
                    Transform::ExpertRows {
                        experts: n,
                        transpose: name == "w2",
                    },
                )?;
            }
        } else {
            let src = format!("model.layers.{i}");
            inv.plain(
                &format!("{src}.input_layernorm.weight"),
                &format!("{dst}.attn_norm.weight"),
                &[h],
            )?;
            for (name, target, shape) in [
                ("q", "q", [q, h]),
                ("k", "k", [k, h]),
                ("v", "v", [k, h]),
                ("o", "output", [h, q]),
            ] {
                inv.plain(
                    &format!("{src}.self_attn.{name}_proj.weight"),
                    &format!("{dst}.attn_{target}.weight"),
                    &shape,
                )?;
            }
            if i < dense {
                inv.mlp(&format!("{src}.mlp"), &dst, "", dense_ff, h)?;
            } else {
                inv.plain(
                    &format!("{src}.mlp.gate.weight"),
                    &format!("{dst}.ffn_gate_inp.weight"),
                    &[n, h],
                )?;
                inv.routed(&format!("{src}.mlp"), &dst, n, ff, h)?;
            }
        }
    }
    ensure!(
        inv.pending.is_empty(),
        "Unexpected {arch} tensor {:?}",
        inv.pending.keys().next()
    );
    Ok(Plan {
        arch: arch.into(),
        metadata: m,
        tensors: inv.weights,
        vocab,
        rope_freqs: None,
        longrope: None,
    })
}
