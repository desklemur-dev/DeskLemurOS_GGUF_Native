// SPDX-License-Identifier: MIT
// Copyright (c) 2026 desklemur-dev

//! Latent attention with separate low-rank projections. Keep the order of
//! the value and non-rotating key channels within each head.
use crate::{
    classic::{number, positive},
    experts::Inventory,
    model::{rotary, Plan},
    source::Tensor,
    Value,
};
use anyhow::{ensure, Context, Result};
use serde_json::Value as Json;
use std::collections::BTreeMap;

pub const MODELS: &[(&str, &str, &str)] = &[("MiniCPM3ForCausalLM", "minicpm3", "minicpm3")];

pub fn plan(c: &Json, tensors: &BTreeMap<String, Tensor>) -> Result<Plan> {
    let arch = "minicpm3";
    let size = |name: &str| -> Result<usize> {
        let n = number(c, &[name], None)?;
        ensure!((1..=1_048_576).contains(&n), "Invalid {name}");
        Ok(n)
    };
    let h = size("hidden_size")?;
    let vocab = size("vocab_size")?;
    let n = size("num_hidden_layers")?;
    let heads = size("num_attention_heads")?;
    let ff = size("intermediate_size")?;
    let rank = size("kv_lora_rank")?;
    let nope = size("qk_nope_head_dim")?;
    let rot = size("qk_rope_head_dim")?;
    let value = number(c, &["v_head_dim"], Some(h / heads))?;
    ensure!(
        n <= 512 && rot.is_multiple_of(2) && value > 0 && value <= 1_048_576 && heads <= 4096,
        "Invalid latent attention dimensions"
    );
    ensure!(
        number(c, &["num_key_value_heads"], Some(heads))? == heads
            && c["attention_bias"] != true
            && c["mlp_bias"] != true,
        "Unsupported latent attention layout"
    );
    let tied =
        serde_json::from_value::<Option<bool>>(c["tie_word_embeddings"].clone())?.unwrap_or(false);
    for (key, v) in [
        ("scale_depth", 1.4),
        ("dim_model_base", 256.),
        ("scale_emb", 12.),
    ] {
        ensure!(
            positive(&c[key], v)? == v,
            "The runtime requires {key} = {v}"
        );
    }
    ensure!(
        c["hidden_act"].is_null() || c["hidden_act"] == "silu",
        "Expected gated SiLU"
    );
    let mut metadata = BTreeMap::from([("general.architecture".into(), Value::Str(arch.into()))]);
    for (key, x) in [
        (
            "context_length",
            number(c, &["max_position_embeddings"], None)?,
        ),
        ("vocab_size", vocab),
        ("embedding_length", h),
        ("feed_forward_length", ff),
        ("block_count", n),
        ("attention.head_count", heads),
        ("attention.head_count_kv", heads),
        ("attention.key_length", nope + rot),
        ("attention.value_length", value),
        ("attention.kv_lora_rank", rank),
        ("rope.dimension_count", rot),
    ] {
        ensure!(x > 0, "Invalid {key}");
        metadata.insert(format!("{arch}.{key}"), Value::U32(x.try_into()?));
    }
    metadata.insert(
        format!("{arch}.attention.layer_norm_rms_epsilon"),
        Value::F32(positive(&c["rms_norm_eps"], 1e-5)?),
    );
    let rope_freqs = rotary(c, arch, rot as u32, &mut metadata)?;
    let mut inv = Inventory {
        pending: tensors.iter().map(|(k, t)| (k.as_str(), t)).collect(),
        weights: Vec::new(),
    };
    inv.plain(
        "model.embed_tokens.weight",
        "token_embd.weight",
        &[vocab, h],
    )?;
    inv.plain("model.norm.weight", "output_norm.weight", &[h])?;
    if !tied {
        inv.plain("lm_head.weight", "output.weight", &[vocab, h])?;
    } else if inv.pending.contains_key("lm_head.weight") {
        inv.check("lm_head.weight", &[vocab, h])?;
    }
    let q_rank = size("q_lora_rank")?;
    metadata.insert(
        format!("{arch}.attention.q_lora_rank"),
        Value::U32(q_rank as u32),
    );
    for i in 0..n {
        let mut add = |src: &str, dst: &str, shape: &[usize]| {
            inv.plain(
                &format!("model.layers.{i}.{src}.weight"),
                &format!("blk.{i}.{dst}.weight"),
                shape,
            )
        };
        add("input_layernorm", "attn_norm", &[h])?;
        add("post_attention_layernorm", "ffn_norm", &[h])?;
        add("self_attn.q_a_layernorm", "attn_q_a_norm", &[q_rank])?;
        add("self_attn.q_a_proj", "attn_q_a", &[q_rank, h])?;
        add(
            "self_attn.q_b_proj",
            "attn_q_b",
            &[heads * (nope + rot), q_rank],
        )?;
        add("mlp.gate_proj", "ffn_gate", &[ff, h])?;
        add(
            "self_attn.kv_a_proj_with_mqa",
            "attn_kv_a_mqa",
            &[rank + rot, h],
        )?;
        add("self_attn.kv_a_layernorm", "attn_kv_a_norm", &[rank])?;
        add(
            "self_attn.kv_b_proj",
            "attn_kv_b",
            &[heads * (nope + value), rank],
        )?;
        add("self_attn.o_proj", "attn_output", &[h, heads * value])?;
        add("mlp.up_proj", "ffn_up", &[ff, h])?;
        add("mlp.down_proj", "ffn_down", &[h, ff])?;
    }
    if let Some(k) = inv.pending.keys().next() {
        anyhow::bail!("Unexpected {arch} tensor {k}");
    }
    Ok(Plan {
        arch: arch.into(),
        vocab,
        metadata,
        tensors: inv.weights,
        rope_freqs,
        longrope: None,
    })
}

// Validate and export both frequency vectors together. Run the normal layout
// checks on an otherwise unchanged config with the scaling fields removed.
pub fn longrope(c: &Json, tensors: &BTreeMap<String, Tensor>, params: &Json) -> Result<Plan> {
    ensure!(
        params.is_object() && (c["rope_scaling"].is_null() || c["rope_scaling"] == *params),
        "Conflicting LongRoPE parameters"
    );
    for k in ["rope_type", "type"] {
        ensure!(
            params[k].is_null() || matches!(params[k].as_str(), Some("longrope" | "su")),
            "Ambiguous LongRoPE type"
        );
    }
    let mut base = c.clone();
    let mut ordinary = params.clone();
    for key in [
        "rope_type",
        "type",
        "long_factor",
        "short_factor",
        "factor",
        "attention_factor",
    ] {
        ordinary
            .as_object_mut()
            .context("Expected LongRoPE object")?
            .remove(key);
    }
    base["rope_parameters"] = ordinary;
    base["rope_scaling"] = Json::Null;
    let mut p = crate::model::plan(&base, tensors)?;
    let arch = &p.arch;
    let dim = match p.metadata.get(&format!("{arch}.rope.dimension_count")) {
        Some(Value::U32(n)) => *n as usize,
        _ => anyhow::bail!("Missing rotary dimensions"),
    };
    let factors = |k: &str| -> Result<Vec<f32>> {
        let a = params[k]
            .as_array()
            .with_context(|| format!("Missing {k}"))?;
        ensure!(
            a.len() == dim / 2 && dim > 0 && dim.is_multiple_of(2),
            "Invalid {k} length"
        );
        a.iter()
            .map(|x| {
                ensure!(x.is_number(), "Invalid {k}");
                positive(x, 1.)
            })
            .collect()
    };
    p.longrope = Some([factors("long_factor")?, factors("short_factor")?]);
    let max = number(c, &["max_position_embeddings"], None)?;
    let default = if c["original_max_position_embeddings"].is_null() {
        None
    } else {
        Some(number(c, &["original_max_position_embeddings"], None)?)
    };
    let original = number(params, &["original_max_position_embeddings"], default)?;
    ensure!((2..=max).contains(&original), "Invalid LongRoPE context");
    let ratio = max as f32 / original as f32;
    let attention = positive(
        &params["attention_factor"],
        (1. + ratio.ln() / (original as f32).ln()).sqrt(),
    )?;
    for (name, x) in [
        ("type", Value::Str("longrope".into())),
        ("original_context_length", Value::U32(original as u32)),
        ("factor", Value::F32(positive(&params["factor"], ratio)?)),
        ("attn_factor", Value::F32(attention)),
    ] {
        p.metadata.insert(format!("{arch}.rope.scaling.{name}"), x);
    }
    Ok(p)
}
