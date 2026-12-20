// SPDX-License-Identifier: MIT
// Copyright (c) 2026 desklemur-dev

//! PLaMo's first generation groups shared heads in a different order.
//! PLaMo 3 stores offsets in the normalization tensors.
use crate::{
    classic::{flag, number, positive},
    experts::Inventory,
    model::{rotary, Plan, Transform},
    source::Tensor,
    Value,
};
use anyhow::{bail, ensure, Context, Result};
use serde_json::Value as Json;
use std::collections::BTreeMap;

pub const MODELS: &[(&str, &str, &str)] = &[
    ("PlamoForCausalLM", "plamo", "plamo"),
    ("Plamo3ForCausalLM", "plamo3", "plamo3"),
    ("PLaMo3ForCausalLM", "plamo3", "plamo3"),
];

fn shuffle(heads: usize, kv: usize, d: usize) -> Vec<usize> {
    let mut order = Vec::with_capacity(heads * d);
    for group in 0..kv {
        for i in 0..heads / kv {
            let start = (i * kv + group) * d;
            order.extend(start..start + d);
        }
    }
    order
}

pub fn plan(c: &Json, tensors: &BTreeMap<String, Tensor>) -> Result<Plan> {
    use Transform::{Add, Columns, Identity, Rows};
    let &(_, _, arch) = MODELS
        .iter()
        .find(|(_, k, _)| c["model_type"] == *k)
        .context("Unknown PLaMo variant")?;
    let first = arch == "plamo";
    ensure!(
        c["image_feature_size"].is_null()
            && c["num_experts"].is_null()
            && c["scale_embedding"] != true
            && (c["hidden_act"].is_null() || c["hidden_act"] == "silu")
            && (c["linear_type"].is_null() || c["linear_type"] == "normal"),
        "Expected dense PLaMo text checkpoint"
    );
    let get = |key: &str| number(c, &[key], None);
    let h = get("hidden_size")?;
    let v = get("vocab_size")?;
    let n = get("num_hidden_layers")?;
    let heads = get("num_attention_heads")?;
    let ff = get("intermediate_size")?;
    ensure!(
        (1..=65536).contains(&h)
            && (1..=512).contains(&n)
            && (1..=1_048_576).contains(&ff)
            && (1..=1_048_576).contains(&v)
            && (1..=4096).contains(&heads),
        "Invalid PLaMo dimensions"
    );
    let d = number(c, &["head_dim", "hidden_size_per_head"], Some(h / heads))?;
    let kv = if first {
        // Published PLaMo-13B declares the full head count in
        // num_key_value_heads. Its shared group size determines the real count.
        let shared = number(c, &["n_shared_head"], Some(8))?;
        ensure!(
            shared > 0 && heads.is_multiple_of(shared),
            "Invalid shared head count"
        );
        heads / shared
    } else {
        get("num_key_value_heads")?
    };
    ensure!(
        kv > 0
            && heads.is_multiple_of(kv)
            && (2..=16384).contains(&d)
            && d.is_multiple_of(2)
            && heads * d <= 1_048_576
            && (!first || h == heads * d),
        "Invalid attention width"
    );
    let mut ctx = number(c, &["max_position_embeddings"], first.then_some(4096))?;
    let mut meta = BTreeMap::from([("general.architecture".into(), Value::Str(arch.into()))]);
    let mut set = |name: &str, val| {
        meta.insert(format!("{arch}.{name}"), val);
    };
    let window = number(
        c,
        &["window_size", "sliding_window", "attention_window_size"],
        Some(0),
    )?;
    if !first {
        if window > 0 {
            let period = number(c, &["sliding_window_pattern"], Some(8))?;
            ensure!(period > 0, "Invalid PLaMo 3 SWA period");
            set("attention.sliding_window", Value::U32(window as u32));
            set(
                "attention.sliding_window_pattern",
                Value::U32(period as u32),
            );
            set(
                "rope.freq_base_swa",
                Value::F32(positive(&c["rope_local_theta"], 10000.)?),
            );
        }
        // Limit dynamic extrapolation to the original unscaled context.
        if positive(&c["rope_scaling_factor"], 1.)? != 1. {
            ctx = ctx.min(get("initial_context_length")?);
        }
    } else {
        ensure!(window == 0, "Unsupported PLaMo 1 sliding window");
    }
    ensure!(ctx > 0, "Invalid context");
    for (key, num) in [
        ("embedding_length", h),
        ("block_count", n),
        ("vocab_size", v),
        ("feed_forward_length", ff),
        ("context_length", ctx),
        ("attention.key_length", d),
        ("attention.value_length", d),
        ("rope.dimension_count", d),
    ] {
        set(key, Value::U32(num as u32));
    }
    set("attention.head_count", Value::U32(heads as u32));
    set("attention.head_count_kv", Value::U32(kv as u32));
    set(
        "attention.layer_norm_rms_epsilon",
        Value::F32(positive(&c["rms_norm_eps"], 1e-6)?),
    );
    ensure!(
        rotary(c, arch, d as u32, &mut meta)?.is_none(),
        "Unexpected rotary frequencies"
    );
    let mut inv = Inventory {
        pending: tensors.iter().map(|(s, t)| (s.as_str(), t)).collect(),
        weights: Vec::with_capacity(tensors.len()),
    };
    inv.plain("model.embed_tokens.weight", "token_embd.weight", &[v, h])?;
    inv.add(
        "model.norm.weight",
        "output_norm.weight",
        &[h],
        None,
        if first { Identity } else { Add(1.) },
    )?;
    if tensors.contains_key("lm_head.weight") {
        inv.plain("lm_head.weight", "output.weight", &[v, h])?;
    } else {
        ensure!(
            !first && flag(c, "tie_word_embeddings", false)?,
            "Missing PLaMo output"
        );
    }
    for i in 0..n {
        let src = format!("model.layers.layers.{i}");
        let dst = format!("blk.{i}");
        for key in ["self_attn.rotary_emb.inv_freq", "mixer.rotary_emb.inv_freq"] {
            let name = format!("{src}.{key}");
            if tensors.contains_key(&name) {
                inv.check(&name, &[d / 2])?;
            }
        }
        let mut map = |s: &str, t: &str, shape: &[usize], op| {
            inv.add(
                &format!("{src}.{s}"),
                &format!("{dst}.{t}"),
                shape,
                None,
                op,
            )
        };
        if first {
            let order = shuffle(heads, kv, d);
            map("norm.weight", "attn_norm.weight", &[h], Identity)?;
            map(
                "self_attn.q_proj.weight",
                "attn_q.weight",
                &[h, h],
                Rows(order.clone()),
            )?;
            map(
                "self_attn.k_proj.weight",
                "attn_k.weight",
                &[kv * d, h],
                Identity,
            )?;
            map(
                "self_attn.v_proj.weight",
                "attn_v.weight",
                &[kv * d, h],
                Identity,
            )?;
            map(
                "self_attn.o_proj.weight",
                "attn_output.weight",
                &[h, h],
                Columns(order),
            )?;
            inv.mlp(&format!("{src}.mlp"), &dst, "", ff, h)?;
            continue;
        }
        for (s, t, bias) in [
            ("pre_mixer_norm", "attn_norm.weight", 1.),
            ("pre_mlp_norm", "ffn_norm.weight", 1.),
            ("post_mixer_norm", "post_attention_norm", 0.2),
            ("post_mlp_norm", "post_ffw_norm", 1. / 5f32.powf(1.5)),
        ] {
            map(&format!("{s}.weight"), t, &[h], Add(bias))?;
        }
        map(
            "mlp.gate_up_proj.weight",
            "ffn_up.weight",
            &[2 * ff, h],
            Identity,
        )?;
        map(
            "mlp.down_proj.weight",
            "ffn_down.weight",
            &[h, ff],
            Identity,
        )?;
        map(
            "mixer.qkv_proj.weight",
            "attn_qkv.weight",
            &[(heads + 2 * kv) * d, h],
            Identity,
        )?;
        map(
            "mixer.o_proj.weight",
            "attn_output.weight",
            &[h, heads * d],
            Identity,
        )?;
        for p in ["q", "k"] {
            map(
                &format!("mixer.{p}_norm.weight"),
                &format!("attn_{p}_norm.weight"),
                &[d],
                Add(1.),
            )?;
        }
    }
    if let Some(name) = inv.pending.keys().next() {
        bail!("Unexpected PLaMo tensor {name}");
    }
    Ok(Plan {
        arch: arch.into(),
        vocab: v,
        metadata: meta,
        tensors: inv.weights,
        rope_freqs: None,
        longrope: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn groups_shared_heads_preserving_coordinate_order() {
        assert_eq!(shuffle(6, 2, 2), [0, 1, 4, 5, 8, 9, 2, 3, 6, 7, 10, 11]);
    }
}
