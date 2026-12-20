// SPDX-License-Identifier: MIT
// Copyright (c) 2026 desklemur-dev

//! Decoder-only Gemma checkpoints. This deliberately excludes multimodal
//! wrappers, assistants, and variants such as Gemma 3n with different graphs.
use crate::{
    model::{Plan, Transform, Weight},
    source::Tensor,
    Value,
};
use anyhow::{bail, ensure, Context, Result};
use serde_json::Value as Json;
use std::collections::BTreeMap;

pub const MODELS: &[(&str, &str, &str)] = &[
    ("GemmaForCausalLM", "gemma", "gemma"),
    ("Gemma2ForCausalLM", "gemma2", "gemma2"),
    ("Gemma3ForCausalLM", "gemma3_text", "gemma3"),
    ("Gemma4ForCausalLM", "gemma4_text", "gemma4"),
];

fn uint(c: &Json, name: &str, fallback: u32) -> Result<u32> {
    if c[name].is_null() {
        return Ok(fallback);
    }
    c[name]
        .as_u64()
        .and_then(|n| n.try_into().ok())
        .with_context(|| format!("Invalid Gemma {name}"))
}

fn positive(c: &Json, name: &str, fallback: f32) -> Result<f32> {
    let value = if c[name].is_null() {
        fallback
    } else {
        c[name]
            .as_f64()
            .with_context(|| format!("Expected a number for {name}"))? as f32
    };
    ensure!(value.is_finite() && value > 0., "Invalid Gemma {name}");
    Ok(value)
}

fn window_mask(c: &Json, arch: &str, layers: usize) -> Result<Vec<bool>> {
    if let Some(types) = c["layer_types"].as_array() {
        ensure!(types.len() == layers, "Incorrect Gemma layer_types length");
        return types
            .iter()
            .map(|ty| match ty.as_str() {
                Some("sliding_attention") => Ok(true),
                Some("full_attention") => Ok(false),
                _ => bail!("Unknown Gemma attention type {ty}"),
            })
            .collect();
    }
    ensure!(c["layer_types"].is_null(), "Invalid Gemma layer_types");
    let default = match arch {
        "gemma" => 1,
        "gemma2" => 2,
        _ => 6,
    };
    let period = uint(
        c,
        "sliding_window_pattern",
        uint(c, "_sliding_window_pattern", default)?,
    )? as usize;
    ensure!(period > 0, "Invalid sliding_window_pattern");
    let mut mask: Vec<bool> = (1..=layers).map(|i| i % period != 0).collect();
    if arch == "gemma4" {
        mask[layers - 1] = false;
    }
    Ok(mask)
}

// Gemma 4 stores global dimensions either at the top level or as overrides
// on the full-attention layers. GGUF has a single global head dimension.
fn global_dims(c: &Json, mask: &[bool], kv: u32) -> Result<(u32, u32)> {
    let mut dim = uint(c, "global_head_dim", 0)?;
    let mut keys = uint(c, "num_global_key_value_heads", 0)?;
    if !c["per_layer_config"].is_null() {
        for (name, value) in c["per_layer_config"]
            .as_object()
            .context("Invalid per_layer_config")?
        {
            let i = name.parse::<usize>()?;
            ensure!(
                mask.get(i) == Some(&false),
                "Invalid Gemma 4 global override"
            );
            for key in value
                .as_object()
                .context("Invalid Gemma 4 per-layer entry")?
                .keys()
            {
                ensure!(
                    matches!(key.as_str(), "head_dim" | "num_key_value_heads"),
                    "Unsupported per-layer override {key}"
                );
            }
            for (key, dst) in [("head_dim", &mut dim), ("num_key_value_heads", &mut keys)] {
                let n = uint(value, key, *dst)?;
                ensure!(*dst == 0 || n == *dst, "Inconsistent Gemma 4 {key}");
                *dst = n;
            }
        }
    }
    ensure!(
        dim > 0 && dim <= 16384 && dim % 2 == 0,
        "Missing or invalid global_head_dim"
    );
    Ok((dim, if keys == 0 { kv } else { keys }))
}

fn rope(
    c: &Json,
    arch: &str,
    dim: u32,
    metadata: &mut BTreeMap<String, Value>,
) -> Result<Option<Vec<f32>>> {
    let params = &c["rope_parameters"];
    let legacy = &c["rope_scaling"];
    ensure!(
        (params.is_null() || params.is_object()) && (legacy.is_null() || legacy.is_object()),
        "Invalid Gemma rotary settings"
    );
    let full = if !params["full_attention"].is_null() {
        &params["full_attention"]
    } else if params.is_null() {
        legacy
    } else {
        params
    };
    ensure!(
        legacy.is_null() || legacy == full,
        "Conflicting Gemma rotary scaling"
    );
    let local = &params["sliding_attention"];
    ensure!(
        (local.is_null() || local.is_object()) && (full.is_null() || full.is_object()),
        "Invalid Gemma rotary overrides"
    );
    for scope in [local, full] {
        let (a, b) = (&scope["rope_type"], &scope["type"]);
        ensure!(
            (a.is_null() || a.is_string())
                && (b.is_null() || b.is_string())
                && (a.is_null() || b.is_null() || a == b),
            "Ambiguous Gemma RoPE type"
        );
        for key in ["mrope_section", "long_factor", "short_factor"] {
            ensure!(scope[key].is_null(), "Unsupported Gemma RoPE setting {key}");
        }
    }
    let mut put = |k: &str, v| {
        metadata.insert(format!("{arch}.rope.{k}"), v);
    };
    let global_default = if matches!(arch, "gemma3" | "gemma4") {
        1e6
    } else {
        1e4
    };
    let theta = positive(
        full,
        "rope_theta",
        positive(c, "rope_theta", global_default)?,
    )?;
    put("freq_base", Value::F32(theta));
    if arch != "gemma" {
        ensure!(
            matches!(
                local["rope_type"]
                    .as_str()
                    .or_else(|| local["type"].as_str()),
                None | Some("default")
            ) && positive(local, "factor", 1.)? == 1.
                && positive(local, "partial_rotary_factor", 1.)? == 1.,
            "Unsupported Gemma sliding RoPE"
        );
        let base = if arch == "gemma2" { theta } else { 1e4 };
        put(
            "freq_base_swa",
            Value::F32(positive(
                local,
                "rope_theta",
                positive(c, "rope_local_base_freq", base)?,
            )?),
        );
    }
    let kind = full["rope_type"]
        .as_str()
        .or_else(|| full["type"].as_str())
        .unwrap_or("default");
    let fraction = positive(
        full,
        "partial_rotary_factor",
        positive(c, "partial_rotary_factor", 1.)?,
    )?;
    if arch == "gemma4" {
        ensure!(
            kind == "proportional" && fraction <= 1. && positive(full, "factor", 1.)? == 1.,
            "Expected Gemma 4 proportional RoPE"
        );
        // GGML rotates paired halves. Freeze the pairs outside the rotary
        // prefix rather than moving K rows that may also be used as V.
        let n = dim as usize / 2;
        let rotated = (fraction * n as f32) as usize;
        ensure!(rotated > 0, "Empty Gemma 4 rotary prefix");
        let mut freqs = vec![1e30; n];
        freqs[..rotated].fill(1.);
        return Ok(Some(freqs));
    }
    ensure!(fraction == 1., "Unsupported partial Gemma rotary embedding");
    match kind {
        "default" | "none" => ensure!(
            positive(full, "factor", 1.)? == 1.,
            "Unexpected RoPE multiplier"
        ),
        "linear" if arch == "gemma3" => {
            put("scaling.type", Value::Str(kind.into()));
            put("scaling.factor", Value::F32(positive(full, "factor", 0.)?));
        }
        _ => bail!("Unsupported {arch} RoPE type {kind}"),
    }
    Ok(None)
}

pub fn plan(c: &Json, tensors: &BTreeMap<String, Tensor>) -> Result<Plan> {
    let &(_, _, arch) = MODELS
        .iter()
        .find(|&&(_, kind, _)| c["model_type"] == kind)
        .context("Unknown Gemma configuration")?;
    let fourth = arch == "gemma4";
    let third = arch == "gemma3";
    let first = arch == "gemma";
    for flag in [
        "tie_word_embeddings",
        "attention_bias",
        "mlp_bias",
        "attention_k_eq_v",
        "enable_moe_block",
        "use_double_wide_mlp",
    ] {
        ensure!(
            c[flag].is_null() || c[flag].is_boolean(),
            "Invalid Gemma flag {flag}"
        );
    }
    let tied = c["tie_word_embeddings"].as_bool().unwrap_or(true);
    ensure!(tied || third || fourth, "{arch} requires tied embeddings");
    ensure!(
        c["attention_bias"] != true
            && c["mlp_bias"] != true
            && c["is_causal"] != false
            && (c["use_bidirectional_attention"].is_null()
                || c["use_bidirectional_attention"] == false
                || (fourth && c["use_bidirectional_attention"] == "vision")),
        "Unsupported Gemma attention or bias"
    );
    let act = c["hidden_activation"]
        .as_str()
        .or_else(|| c["hidden_act"].as_str());
    ensure!(
        matches!(act, None | Some("gelu" | "gelu_pytorch_tanh" | "gelu_new")),
        "Expected a GELU decoder"
    );
    let size = |name: &str| -> Result<u32> {
        let n = uint(c, name, 0)?;
        ensure!(n > 0, "Missing or invalid {name}");
        Ok(n)
    };
    let layers = size("num_hidden_layers")?;
    ensure!(layers <= 512, "Too many Gemma layers");
    let h = size("hidden_size")?;
    let ff = size("intermediate_size")?;
    let vocab = size("vocab_size")?;
    let heads = size("num_attention_heads")?;
    let kv = uint(c, "num_key_value_heads", heads)?;
    let dim = uint(c, "head_dim", 256)?;
    ensure!(dim > 0 && dim <= 16384 && dim % 2 == 0, "Invalid head_dim");
    let mask = window_mask(c, arch, layers as usize)?;
    ensure!(
        first || third || mask.contains(&true),
        "{arch} needs a sliding attention layer"
    );
    let (global_dim, global_kv) = if fourth {
        global_dims(c, &mask, kv)?
    } else {
        (dim, kv)
    };
    for (d, k) in [(dim, kv), (global_dim, global_kv)] {
        ensure!(
            k > 0 && heads % k == 0 && heads.checked_mul(d).is_some(),
            "Invalid Gemma head counts"
        );
    }
    if arch == "gemma2" || third {
        // The runtime derives the 27B attention scale from width rather than head_dim.
        let scalar = if (third && layers == 62) || (arch == "gemma2" && layers == 46) {
            h / heads
        } else {
            dim
        };
        ensure!(
            positive(c, "query_pre_attn_scalar", scalar as f32)? == scalar as f32,
            "Unsupported Gemma attention scale"
        );
    }
    let mut metadata = BTreeMap::from([("general.architecture".into(), Value::Str(arch.into()))]);
    let mut set = |key: &str, v| {
        metadata.insert(format!("{arch}.{key}"), v);
    };
    for (name, n) in [
        ("block_count", layers),
        ("context_length", size("max_position_embeddings")?),
        ("embedding_length", h),
        ("feed_forward_length", ff),
        ("vocab_size", vocab),
        ("attention.head_count", heads),
        ("attention.head_count_kv", kv),
        ("attention.key_length", global_dim),
        ("attention.value_length", global_dim),
        ("rope.dimension_count", global_dim),
    ] {
        set(name, Value::U32(n));
    }
    set(
        "attention.layer_norm_rms_epsilon",
        Value::F32(positive(c, "rms_norm_eps", 1e-6)?),
    );
    if arch == "gemma2" {
        for (key, default) in [
            ("attn_logit_softcapping", 50.),
            ("final_logit_softcapping", 30.),
        ] {
            ensure!(c.get(key) != Some(&Json::Null), "Gemma 2 requires {key}");
            set(key, Value::F32(positive(c, key, default)?));
        }
    } else {
        ensure!(
            c["attn_logit_softcapping"].is_null(),
            "Unexpected attention softcap"
        );
        if !c["final_logit_softcapping"].is_null() {
            ensure!(!first, "Unexpected Gemma 1 softcap");
            set(
                "final_logit_softcapping",
                Value::F32(positive(c, "final_logit_softcapping", 0.)?),
            );
        }
    }
    if first {
        ensure!(
            !mask.contains(&true),
            "Gemma 1 does not support sliding attention"
        );
    } else {
        if mask.contains(&true) || fourth {
            let window = uint(c, "sliding_window", if fourth { 512 } else { 4096 })?;
            ensure!(
                window > 0 && c.get("sliding_window") != Some(&Json::Null),
                "Invalid Gemma window"
            );
            set("attention.sliding_window", Value::U32(window));
        }
        if !fourth {
            let period = mask
                .iter()
                .position(|&sliding| !sliding)
                .map_or(0, |i| i + 1);
            ensure!(
                mask.iter()
                    .enumerate()
                    .all(|(i, &sw)| sw == (period == 0 || (i + 1) % period != 0)),
                "Non-periodic Gemma sliding attention"
            );
            set(
                "attention.sliding_window_pattern",
                Value::U32(period as u32),
            );
        }
    }
    let shared = uint(c, "num_kv_shared_layers", 0)?;
    let pl = uint(c, "hidden_size_per_layer_input", 0)?;
    let experts = uint(c, "num_experts", 0)?;
    ensure!(
        shared < layers && (fourth || (shared == 0 && pl == 0 && experts == 0)),
        "Invalid Gemma layer settings"
    );
    let start = layers - shared;
    let mut widths = vec![ff; layers as usize];
    let mut expert_width = 0;
    if fourth {
        // The pinned runtime reuses exactly the last local and last global
        // KV producers at offsets -2 and -1 from the shared region.
        ensure!(
            start >= 2 && !mask[mask.len() - 1],
            "Gemma 4 requires two KV producers and a final global layer"
        );
        for &sw in &mask[start as usize..] {
            ensure!(
                mask[start as usize - (if sw { 2 } else { 1 })] == sw,
                "Gemma 4 shared layer has no compatible KV source"
            );
        }
        if pl > 0 {
            ensure!(
                uint(c, "vocab_size_per_layer_input", vocab)? == vocab,
                "Gemma 4 per-layer vocabulary mismatch"
            );
        }
        set(
            "attention.sliding_window_pattern",
            Value::Bools(mask.clone()),
        );
        set("attention.shared_kv_layers", Value::U32(shared));
        set("embedding_length_per_layer_input", Value::U32(pl));
        for name in [
            "attention.key_length_swa",
            "attention.value_length_swa",
            "rope.dimension_count_swa",
        ] {
            set(name, Value::U32(dim));
        }
        if global_kv != kv {
            set(
                "attention.head_count_kv",
                Value::U32s(
                    mask.iter()
                        .map(|&sw| if sw { kv } else { global_kv })
                        .collect(),
                ),
            );
        }
        if c["use_double_wide_mlp"] == true {
            widths[start as usize..].fill(ff.checked_mul(2).context("Gemma 4 FFN width overflow")?);
            set("feed_forward_length", Value::U32s(widths.clone()));
        }
        ensure!(
            (experts > 0) == (c["enable_moe_block"] == true),
            "Conflicting Gemma 4 expert settings"
        );
        if experts > 0 {
            let active = size("top_k_experts")?;
            expert_width = uint(
                c,
                "moe_intermediate_size",
                uint(c, "expert_intermediate_size", 0)?,
            )?;
            ensure!(
                (2..=1024).contains(&experts)
                    && active <= experts
                    && expert_width > 0
                    && expert_width <= u32::MAX / 2,
                "Invalid Gemma 4 experts"
            );
            set("expert_count", Value::U32(experts));
            set("expert_used_count", Value::U32(active));
            set("expert_feed_forward_length", Value::U32(expert_width));
        }
    }
    let rope_freqs = rope(c, arch, global_dim, &mut metadata)?;
    let mut pending: BTreeMap<_, _> = tensors.iter().map(|(name, t)| (name.as_str(), t)).collect();
    let mut weights = Vec::with_capacity(tensors.len());
    let h = h as usize;
    let vocab = vocab as usize;
    let pl = pl as usize;
    let d = global_dim as usize;
    let local = dim as usize;
    let p = pl
        .checked_mul(layers as usize)
        .context("Gemma per-layer input width overflow")?;
    // Earlier Transformers versions saved precomputed RoPE frequencies.
    let mut derived = |name: &str, size: usize| -> Result<()> {
        if let Some(t) = pending.remove(name) {
            ensure!(t.shape == [size], "Invalid {name} shape");
        }
        Ok(())
    };
    derived("model.rotary_emb.inv_freq", d / 2)?;
    if third || fourth {
        derived("model.rotary_emb_local.inv_freq", local / 2)?;
        derived("model.rotary_emb.full_attention_inv_freq", d / 2)?;
        derived("model.rotary_emb.sliding_attention_inv_freq", local / 2)?;
    }
    for (i, &sw) in mask.iter().enumerate() {
        derived(
            &format!("model.layers.{i}.self_attn.rotary_emb.inv_freq"),
            if sw { local / 2 } else { d / 2 },
        )?;
    }
    if tied {
        if let Some(output) = pending.remove("lm_head.weight") {
            ensure!(
                output.shape == [vocab, h],
                "Invalid tied Gemma output shape"
            );
        }
    }
    let mut add = |src: &str, dst: &str, dims: &[usize]| -> Result<()> {
        let t = pending
            .remove(src)
            .with_context(|| format!("Missing Gemma tensor {src}"))?;
        ensure!(
            t.shape == dims,
            "{src}: expected shape {dims:?}, got {:?}",
            t.shape
        );
        // The first three generations store a residual scale around 1.0.
        // Gemma 4 stores the absolute scale, including its Q and K norms.
        let transform = if !fourth && src.ends_with("norm.weight") {
            Transform::Add(1.)
        } else if src.ends_with(".router.proj.weight") {
            Transform::F32
        } else {
            Transform::Identity
        };
        weights.push(Weight {
            src: src.into(),
            dst: dst.into(),
            permute_heads: None,
            transform,
        });
        Ok(())
    };
    add(
        "model.embed_tokens.weight",
        "token_embd.weight",
        &[vocab, h],
    )?;
    add("model.norm.weight", "output_norm.weight", &[h])?;
    if !tied {
        add("lm_head.weight", "output.weight", &[vocab, h])?;
    }
    if pl > 0 {
        add(
            "model.embed_tokens_per_layer.weight",
            "per_layer_token_embd.weight",
            &[vocab, p],
        )?;
        add(
            "model.per_layer_model_projection.weight",
            "per_layer_model_proj.weight",
            &[p, h],
        )?;
        add(
            "model.per_layer_projection_norm.weight",
            "per_layer_proj_norm.weight",
            &[pl],
        )?;
    }
    for (i, &sw) in mask.iter().enumerate() {
        let mut item = |src: &str, dst: &str, shape: &[usize]| {
            add(
                &format!("model.layers.{i}.{src}"),
                &format!("blk.{i}.{dst}"),
                shape,
            )
        };
        let dim = if sw { local } else { d };
        let q = dim * heads as usize;
        let k = dim * (if sw { kv } else { global_kv }) as usize;
        let ff = widths[i] as usize;
        item("input_layernorm.weight", "attn_norm.weight", &[h])?;
        item("self_attn.q_proj.weight", "attn_q.weight", &[q, h])?;
        if third || fourth {
            item("self_attn.q_norm.weight", "attn_q_norm.weight", &[dim])?;
        }
        if i < start as usize {
            item("self_attn.k_proj.weight", "attn_k.weight", &[k, h])?;
            if !fourth || sw || c["attention_k_eq_v"] != true {
                item("self_attn.v_proj.weight", "attn_v.weight", &[k, h])?;
            }
            if third || fourth {
                item("self_attn.k_norm.weight", "attn_k_norm.weight", &[dim])?;
            }
        }
        item("self_attn.o_proj.weight", "attn_output.weight", &[h, q])?;
        if first {
            item("post_attention_layernorm.weight", "ffn_norm.weight", &[h])?;
        } else {
            item(
                "post_attention_layernorm.weight",
                "post_attention_norm.weight",
                &[h],
            )?;
            item("pre_feedforward_layernorm.weight", "ffn_norm.weight", &[h])?;
            item(
                "post_feedforward_layernorm.weight",
                "post_ffw_norm.weight",
                &[h],
            )?;
        }
        item("mlp.gate_proj.weight", "ffn_gate.weight", &[ff, h])?;
        item("mlp.up_proj.weight", "ffn_up.weight", &[ff, h])?;
        item("mlp.down_proj.weight", "ffn_down.weight", &[h, ff])?;
        if fourth && tensors.contains_key(&format!("model.layers.{i}.layer_scalar")) {
            item("layer_scalar", "layer_output_scale.weight", &[1])?;
        }
        if pl > 0 {
            item("per_layer_input_gate.weight", "inp_gate.weight", &[pl, h])?;
            item("per_layer_projection.weight", "proj.weight", &[h, pl])?;
            item("post_per_layer_input_norm.weight", "post_norm.weight", &[h])?;
        }
        if experts > 0 {
            let e = experts as usize;
            let f = expert_width as usize;
            item("router.proj.weight", "ffn_gate_inp.weight", &[e, h])?;
            item("router.scale", "ffn_gate_inp.scale", &[h])?;
            item("router.per_expert_scale", "ffn_down_exps.scale", &[e])?;
            item(
                "pre_feedforward_layernorm_2.weight",
                "pre_ffw_norm_2.weight",
                &[h],
            )?;
            item(
                "post_feedforward_layernorm_1.weight",
                "post_ffw_norm_1.weight",
                &[h],
            )?;
            item(
                "post_feedforward_layernorm_2.weight",
                "post_ffw_norm_2.weight",
                &[h],
            )?;
            item(
                "experts.gate_up_proj",
                "ffn_gate_up_exps.weight",
                &[e, f * 2, h],
            )?;
            item("experts.down_proj", "ffn_down_exps.weight", &[e, h, f])?;
        }
    }
    if let Some(src) = pending.keys().next() {
        bail!("Unexpected {arch} tensor {src}");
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::source::Dtype;
    use serde_json::json;
    fn fixture(arch: &str) -> (Json, BTreeMap<String, Tensor>) {
        let mut c = json!({
            "model_type":arch, "vocab_size":32, "num_hidden_layers":2,
            "hidden_size":16,"intermediate_size":32,"max_position_embeddings":64,
            "num_attention_heads":2,"num_key_value_heads":1,"head_dim":8
        });
        if arch == "gemma4_text" {
            c["global_head_dim"] = 16.into();
            c["attention_k_eq_v"] = true.into();
            c["rope_parameters"] = json!({
                "full_attention":{"rope_type":"proportional","partial_rotary_factor":0.25},
                "sliding_attention":{"rope_type":"default","rope_theta":12000}
            });
        }
        let mut tensors = BTreeMap::new();
        let mut insert = |name: &str, shape: &[usize]| {
            tensors.insert(
                name.to_string(),
                Tensor {
                    path: Default::default(),
                    dtype: Dtype::F32,
                    offset: 0,
                    shape: shape.to_vec(),
                },
            );
        };
        insert("model.embed_tokens.weight", &[32, 16]);
        insert("model.norm.weight", &[16]);
        for i in 0..2 {
            let mut item = |name: &str, dims: &[usize]| {
                insert(&format!("model.layers.{i}.{name}.weight"), dims)
            };
            let different = arch == "gemma4_text" && i == 1;
            let d = if different { 16 } else { 8 };
            item("input_layernorm", &[16]);
            item("post_attention_layernorm", &[16]);
            if arch != "gemma" {
                item("pre_feedforward_layernorm", &[16]);
                item("post_feedforward_layernorm", &[16]);
            }
            if matches!(arch, "gemma3_text" | "gemma4_text") {
                item("self_attn.q_norm", &[d]);
                item("self_attn.k_norm", &[d]);
            }
            item("self_attn.q_proj", &[d * 2, 16]);
            item("self_attn.k_proj", &[d, 16]);
            if !different {
                item("self_attn.v_proj", &[d, 16]);
            }
            item("self_attn.o_proj", &[16, d * 2]);
            item("mlp.gate_proj", &[32, 16]);
            item("mlp.up_proj", &[32, 16]);
            item("mlp.down_proj", &[16, 32]);
        }
        (c, tensors)
    }

    #[test]
    fn gemma_norms_and_attention_layouts() {
        for &(_, kind, arch) in MODELS {
            let (c, mut tensors) = fixture(kind);
            let p = plan(&c, &tensors).unwrap();
            assert_eq!(p.arch, arch);
            let mut shifted = 0;
            for w in &p.tensors {
                assert!(w.permute_heads.is_none());
                assert_eq!(
                    matches!(w.transform, Transform::Add(1.)),
                    arch != "gemma4" && w.src.ends_with("norm.weight")
                );
                shifted += usize::from(matches!(w.transform, Transform::Add(1.)));
            }
            match arch {
                "gemma" => assert_eq!(shifted, 5),
                "gemma2" => {
                    assert_eq!(shifted, 9);
                    assert!(matches!(
                        p.metadata["gemma2.attention.sliding_window_pattern"],
                        Value::U32(2)
                    ));
                    assert!(matches!(
                        p.metadata["gemma2.final_logit_softcapping"],
                        Value::F32(30.)
                    ));
                }
                "gemma3" => assert_eq!(shifted, 13),
                "gemma4" => {
                    assert_eq!(shifted, 0);
                    assert!(
                        matches!(&p.metadata["gemma4.attention.sliding_window_pattern"], Value::Bools(v) if v==&[true,false])
                    );
                    assert_eq!(
                        p.rope_freqs.unwrap(),
                        vec![1., 1., 1e30, 1e30, 1e30, 1e30, 1e30, 1e30]
                    );
                    assert!(!p.tensors.iter().any(|w| w.dst == "blk.1.attn_v.weight"));
                }
                _ => unreachable!(),
            }
            tensors
                .get_mut("model.layers.0.self_attn.k_proj.weight")
                .unwrap()
                .shape
                .reverse();
            assert!(plan(&c, &tensors).is_err());
        }
    }

    #[test]
    fn gemma4_shared_key_layers_consume_only_query_weights() {
        let (mut c, mut tensors) = fixture("gemma4_text");
        c["num_hidden_layers"] = 4.into();
        c["num_kv_shared_layers"] = 2.into();
        c["use_double_wide_mlp"] = true.into();
        c["layer_types"] = json!([
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "full_attention"
        ]);
        c["global_head_dim"] = Json::Null;
        c["per_layer_config"] = json!({"1":{"head_dim":16},"3":{"head_dim":16}});
        for (name, mut tensor) in tensors.clone() {
            if !name.starts_with("model.layers.")
                || name.contains(".self_attn.k_")
                || name.contains(".self_attn.v_")
            {
                continue;
            }
            if name.ends_with(".mlp.down_proj.weight") {
                tensor.shape = vec![16, 64];
            }
            if name.ends_with(".mlp.gate_proj.weight") || name.ends_with(".mlp.up_proj.weight") {
                tensor.shape = vec![64, 16];
            }
            tensors.insert(
                name.replace("layers.0.", "layers.2.")
                    .replace("layers.1.", "layers.3."),
                tensor,
            );
        }
        let p = plan(&c, &tensors).unwrap();
        assert!(
            matches!(&p.metadata["gemma4.feed_forward_length"],Value::U32s(v) if v==&[32,32,64,64])
        );
        assert!(p.tensors.iter().any(|w| w.dst == "blk.2.attn_q.weight"));
        assert!(!p.tensors.iter().any(|w| w.dst == "blk.2.attn_k.weight"));
        c["per_layer_config"]["3"]["head_dim"] = 8.into();
        assert!(plan(&c, &tensors).is_err());
    }

    #[test]
    fn gemma4_packed_experts_validate_shapes_and_keep_router_precision() {
        let (mut c, mut tensors) = fixture("gemma4_text");
        c["enable_moe_block"] = true.into();
        c["num_experts"] = 4.into();
        c["top_k_experts"] = 2.into();
        c["moe_intermediate_size"] = 32.into();
        let reference = tensors["model.norm.weight"].clone();
        for i in 0..2 {
            for (suffix, shape) in [
                ("router.proj.weight", vec![4, 16]),
                ("router.scale", vec![16]),
                ("router.per_expert_scale", vec![4]),
                ("post_feedforward_layernorm_1.weight", vec![16]),
                ("post_feedforward_layernorm_2.weight", vec![16]),
                ("pre_feedforward_layernorm_2.weight", vec![16]),
                ("experts.gate_up_proj", vec![4, 64, 16]),
                ("experts.down_proj", vec![4, 16, 32]),
            ] {
                tensors.insert(
                    format!("model.layers.{i}.{suffix}"),
                    Tensor {
                        shape,
                        ..reference.clone()
                    },
                );
            }
        }
        let p = plan(&c, &tensors).unwrap();
        assert!(matches!(p.metadata["gemma4.expert_count"], Value::U32(4)));
        assert!(
            p.tensors
                .iter()
                .any(|w| w.dst == "blk.0.ffn_gate_inp.weight"
                    && matches!(w.transform, Transform::F32))
        );
        tensors
            .get_mut("model.layers.1.experts.gate_up_proj")
            .unwrap()
            .shape
            .swap(1, 2);
        assert!(plan(&c, &tensors).is_err());
    }

    #[test]
    fn gemma3_global_scaling_and_refusals() {
        let (mut c, tensors) = fixture("gemma3_text");
        c["rope_scaling"] = json!({"rope_type":"linear","factor":8.});
        let p = plan(&c, &tensors).unwrap();
        assert!(matches!(
            p.metadata["gemma3.rope.scaling.factor"],
            Value::F32(8.)
        ));
        c["rope_scaling"]["rope_type"] = "arbitrary".into();
        assert!(plan(&c, &tensors).is_err());
        c["rope_scaling"] = Json::Null;
        c["layer_types"] = json!(["full_attention", "sliding_attention"]);
        assert!(plan(&c, &tensors).is_err());
    }
}
