// SPDX-License-Identifier: MIT
// Copyright (c) 2026 desklemur-dev

//! Multi-head latent attention decoders with a dense prefix and routed experts.
//! The runtime caches a single latent KV stream. Its key and value expansion
//! matrices are separated in the writer so no full checkpoint is materialized.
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
    ("DeepseekV2ForCausalLM", "deepseek_v2", "deepseek2"),
    ("DeepseekV3ForCausalLM", "deepseek_v3", "deepseek2"),
    ("Glm4MoeLiteForCausalLM", "glm4_moe_lite", "deepseek2"),
];

#[derive(serde::Deserialize)]
struct Config {
    model_type: String,
    vocab_size: u32,
    hidden_size: u32,
    intermediate_size: u32,
    num_hidden_layers: u32,
    max_position_embeddings: u32,
    num_attention_heads: u32,
    num_key_value_heads: Option<u32>,
    q_lora_rank: Option<u32>,
    kv_lora_rank: u32,
    qk_rope_head_dim: u32,
    qk_nope_head_dim: u32,
    v_head_dim: u32,
    n_routed_experts: u32,
    n_shared_experts: u32,
    num_experts_per_tok: u32,
    moe_intermediate_size: u32,
    n_group: Option<u32>,
    topk_group: Option<u32>,
    moe_layer_freq: Option<u32>,
    first_k_dense_replace: Option<u32>,
    num_nextn_predict_layers: Option<u32>,
    routed_scaling_factor: Option<f32>,
    norm_topk_prob: Option<bool>,
    rms_norm_eps: Option<f32>,
    scoring_func: Option<String>,
    topk_method: Option<String>,
    tie_word_embeddings: Option<bool>,
}

pub fn plan(raw: &Json, tensors: &BTreeMap<String, Tensor>) -> Result<Plan> {
    let c: Config = serde_json::from_value(raw.clone()).context("Invalid MLA configuration")?;
    let h = c.hidden_size;
    let vocab = c.vocab_size;
    let layers = c.num_hidden_layers;
    let next = c.num_nextn_predict_layers.unwrap_or_default();
    let dense = c.first_k_dense_replace.unwrap_or_default();
    let heads = c.num_attention_heads;
    let rank = c.kv_lora_rank;
    let qr = c.q_lora_rank.unwrap_or_default();
    let rot = c.qk_rope_head_dim;
    let nope = c.qk_nope_head_dim;
    let value = c.v_head_dim;
    let experts = c.n_routed_experts;
    let shared = c.n_shared_experts;
    let used = c.num_experts_per_tok;
    let groups = c.n_group.unwrap_or(1);
    let selected = c.topk_group.unwrap_or(1);
    let eps = c.rms_norm_eps.unwrap_or(1e-6);
    let scale = c.routed_scaling_factor.unwrap_or(1.);
    let v2 = c.model_type == "deepseek_v2";
    let sigmoid = match c.scoring_func.as_deref() {
        None => !v2,
        Some("sigmoid") => true,
        Some("softmax") => false,
        _ => bail!("Unsupported MLA scoring function"),
    };
    let correction = match c.topk_method.as_deref() {
        None => !v2,
        Some("noaux_tc") if sigmoid => true,
        Some("greedy") if groups == 1 => false,
        Some("group_limited_greedy") if groups > 1 && !sigmoid => false,
        _ => bail!("Unsupported MLA expert selection"),
    };
    ensure!(
        h > 0
            && vocab > 0
            && c.intermediate_size > 0
            && c.max_position_embeddings > 0
            && (1..=512).contains(&layers)
            && dense < layers
            && next <= 1,
        "Invalid MLA block sizes"
    );
    ensure!(
        heads > 0
            && c.num_key_value_heads.unwrap_or(heads) == heads
            && rank > 0
            && nope > 0
            && value > 0
            && rot > 0
            && rot.is_multiple_of(2),
        "Invalid MLA head sizes"
    );
    // This llama.cpp loader omits the Q low-rank branch for V2 Lite layouts.
    ensure!(
        qr == 0 || !(matches!(layers, 26 | 27) || layers == 48 && vocab == 128256),
        "Unsupported low-rank query for MLA Lite dimensions"
    );
    ensure!(
        (2..=1024).contains(&experts)
            && (1..=experts).contains(&used)
            && shared > 0
            && c.moe_intermediate_size > 0
            && c.moe_layer_freq.unwrap_or(1) == 1,
        "Invalid MLA expert layout"
    );
    ensure!(
        groups == 1 && selected == 1
            || (2..=experts / 2).contains(&groups)
                && experts.is_multiple_of(groups)
                && (1..groups).contains(&selected)
                && used <= experts / groups * selected,
        "Invalid MLA routing groups"
    );
    ensure!(
        eps.is_finite() && eps > 0. && scale.is_finite() && scale > 0.,
        "Invalid MLA normalization or router scale"
    );
    ensure!(
        (raw["hidden_act"].is_null() || raw["hidden_act"] == "silu")
            && ["attention_bias", "mlp_bias", "use_sliding_window"]
                .iter()
                .all(|k| raw[*k].is_null() || raw[*k] == false)
            && [
                "index_topk",
                "index_n_heads",
                "sliding_window",
                "layer_types"
            ]
            .iter()
            .all(|k| raw[*k].is_null()),
        "Unsupported MLA attention or activation"
    );

    let q_dim = nope.checked_add(rot).context("MLA query head overflow")?;
    let kv_dim = rank
        .checked_add(rot)
        .context("MLA compressed key overflow")?;
    let q_rows = heads
        .checked_mul(q_dim)
        .context("MLA query size overflow")?;
    let packed_rows = nope
        .checked_add(value)
        .and_then(|n| heads.checked_mul(n))
        .context("MLA projection size overflow")?;
    let output_cols = heads
        .checked_mul(value)
        .context("MLA output size overflow")?;
    let shared_ff = shared
        .checked_mul(c.moe_intermediate_size)
        .context("MLA shared width overflow")?;
    let arch = "deepseek2";
    let mut metadata = BTreeMap::from([("general.architecture".into(), Value::Str(arch.into()))]);
    for (name, n) in [
        ("vocab_size", vocab),
        ("context_length", c.max_position_embeddings),
        ("embedding_length", h),
        ("feed_forward_length", c.intermediate_size),
        ("block_count", layers + next),
        ("leading_dense_block_count", dense),
        ("attention.head_count", heads),
        ("attention.head_count_kv", 1),
        ("attention.q_lora_rank", qr),
        ("attention.kv_lora_rank", rank),
        ("attention.key_length", kv_dim),
        ("attention.value_length", rank),
        ("attention.key_length_mla", q_dim),
        ("attention.value_length_mla", value),
        ("rope.dimension_count", rot),
        ("expert_count", experts),
        ("expert_shared_count", shared),
        ("expert_used_count", used),
        ("expert_feed_forward_length", c.moe_intermediate_size),
        ("expert_gating_func", if sigmoid { 2 } else { 1 }),
    ] {
        metadata.insert(format!("{arch}.{name}"), Value::U32(n));
    }
    if groups > 1 {
        metadata.insert("deepseek2.expert_group_count".into(), Value::U32(groups));
        metadata.insert(
            "deepseek2.expert_group_used_count".into(),
            Value::U32(selected),
        );
    }
    if next > 0 {
        metadata.insert("deepseek2.nextn_predict_layers".into(), Value::U32(next));
    }
    metadata.insert("deepseek2.expert_weights_scale".into(), Value::F32(scale));
    metadata.insert(
        "deepseek2.expert_weights_norm".into(),
        Value::Bool(c.norm_topk_prob.unwrap_or(!v2)),
    );
    metadata.insert(
        "deepseek2.attention.layer_norm_rms_epsilon".into(),
        Value::F32(eps),
    );
    let p = if raw["rope_parameters"].is_null() {
        &raw["rope_scaling"]
    } else {
        &raw["rope_parameters"]
    };
    if !p["mscale_all_dim"].is_null() {
        let m = p["mscale_all_dim"]
            .as_f64()
            .context("Expected YaRN scale")? as f32;
        ensure!(m.is_finite() && m >= 0., "Invalid YaRN log multiplier");
        // The deepseek2 loader rescales this legacy key by 10.
        metadata.insert(
            "deepseek2.rope.scaling.yarn_log_multiplier".into(),
            Value::F32(0.1 * m),
        );
    }
    let freqs = rotary(raw, arch, rot, &mut metadata)?;

    let mut inv = Inventory {
        pending: tensors.iter().map(|(key, t)| (key.as_str(), t)).collect(),
        weights: Vec::with_capacity(tensors.len()),
    };
    let (h, vocab, rank, heads) = (h as usize, vocab as usize, rank as usize, heads as usize);
    inv.plain(
        "model.embed_tokens.weight",
        "token_embd.weight",
        &[vocab, h],
    )?;
    inv.plain("model.norm.weight", "output_norm.weight", &[h])?;
    if c.tie_word_embeddings.unwrap_or(false) {
        if tensors.contains_key("lm_head.weight") {
            inv.check("lm_head.weight", &[vocab, h])?;
        }
    } else {
        inv.plain("lm_head.weight", "output.weight", &[vocab, h])?;
    }
    for i in 0..layers + next {
        let src = format!("model.layers.{i}");
        let dst = format!("blk.{i}");
        if i >= layers {
            inv.nextn(arch, &src, &dst, h, vocab)?;
        }
        let mut weight = |key: &str, target: &str, dims: &[usize]| {
            inv.plain(
                &format!("{src}.{key}.weight"),
                &format!("{dst}.{target}.weight"),
                dims,
            )
        };
        weight("input_layernorm", "attn_norm", &[h])?;
        weight("post_attention_layernorm", "ffn_norm", &[h])?;
        if qr == 0 {
            weight("self_attn.q_proj", "attn_q", &[q_rows as usize, h])?;
        } else {
            weight("self_attn.q_a_layernorm", "attn_q_a_norm", &[qr as usize])?;
            weight("self_attn.q_a_proj", "attn_q_a", &[qr as usize, h])?;
            weight(
                "self_attn.q_b_proj",
                "attn_q_b",
                &[q_rows as usize, qr as usize],
            )?;
        }
        weight("self_attn.kv_a_layernorm", "attn_kv_a_norm", &[rank])?;
        weight(
            "self_attn.kv_a_proj_with_mqa",
            "attn_kv_a_mqa",
            &[kv_dim as usize, h],
        )?;
        weight(
            "self_attn.o_proj",
            "attn_output",
            &[h, output_cols as usize],
        )?;
        let packed = format!("{src}.self_attn.kv_b_proj.weight");
        inv.check(&packed, &[packed_rows as usize, rank])?;
        for (key, label) in [(true, "k"), (false, "v")] {
            inv.weights.push(Weight {
                src: packed.clone(),
                dst: format!("{dst}.attn_{label}_b.weight"),
                permute_heads: None,
                transform: Transform::Mla {
                    heads,
                    nope: nope as usize,
                    value: value as usize,
                    key,
                },
            });
        }
        let block = format!("{src}.mlp");
        if i < dense {
            inv.mlp(&block, &dst, "", c.intermediate_size as usize, h)?;
        } else {
            inv.add(
                &format!("{block}.gate.weight"),
                &format!("{dst}.ffn_gate_inp.weight"),
                &[experts as usize, h],
                None,
                Transform::F32,
            )?;
            let bias = format!("{block}.gate.e_score_correction_bias");
            if correction {
                inv.plain(
                    &bias,
                    &format!("{dst}.exp_probs_b.bias"),
                    &[experts as usize],
                )?;
            }
            inv.routed(
                &block,
                &dst,
                experts as usize,
                c.moe_intermediate_size as usize,
                h,
            )?;
            inv.mlp(
                &format!("{block}.shared_experts"),
                &dst,
                "_shexp",
                shared_ff as usize,
                h,
            )?;
        }
    }
    if let Some(name) = inv.pending.keys().next() {
        bail!("Unexpected MLA tensor {name}");
    }
    Ok(Plan {
        arch: arch.into(),
        metadata,
        tensors: inv.weights,
        vocab,
        rope_freqs: freqs,
        longrope: None,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::source::Dtype;
    use serde_json::json;

    fn fixture(class: &str, ty: &str) -> (Json, BTreeMap<String, Tensor>) {
        let v2 = ty == "deepseek_v2";
        let next = ty == "glm4_moe_lite";
        let mut c = json!({
            "model_type":ty,"architectures":[class],"hidden_size":32,"num_attention_heads":2,
            "num_key_value_heads":2,"vocab_size":256,"intermediate_size":64,"rms_norm_eps":1e-5,
            "max_position_embeddings":512,"num_hidden_layers":2,"num_experts_per_tok":2,"n_routed_experts":8,
            "n_shared_experts":1,"moe_intermediate_size":32,"first_k_dense_replace":1,
            "kv_lora_rank":32,"qk_nope_head_dim":32,"qk_rope_head_dim":16,"v_head_dim":16,
            "num_nextn_predict_layers": u32::from(next)
        });
        if !v2 {
            c["q_lora_rank"] = json!(32);
            c["topk_method"] = json!("noaux_tc");
            c["n_group"] = json!(4);
            c["topk_group"] = json!(2);
        }
        let mut t = BTreeMap::new();
        let mut put = |key: &str, shape: &[usize]| {
            t.insert(
                key.to_owned(),
                Tensor {
                    path: Default::default(),
                    shape: shape.to_vec(),
                    dtype: Dtype::F32,
                    offset: 0,
                },
            );
        };
        put("model.embed_tokens.weight", &[256, 32]);
        put("model.norm.weight", &[32]);
        put("lm_head.weight", &[256, 32]);
        for i in 0..2 + usize::from(next) {
            let mut layer =
                |key: &str, dims: &[usize]| put(&format!("model.layers.{i}.{key}"), dims);
            layer("input_layernorm.weight", &[32]);
            layer("post_attention_layernorm.weight", &[32]);
            if v2 {
                layer("self_attn.q_proj.weight", &[96, 32]);
            } else {
                layer("self_attn.q_a_proj.weight", &[32, 32]);
                layer("self_attn.q_a_layernorm.weight", &[32]);
                layer("self_attn.q_b_proj.weight", &[96, 32]);
            }
            layer("self_attn.kv_a_layernorm.weight", &[32]);
            layer("self_attn.kv_a_proj_with_mqa.weight", &[48, 32]);
            layer("self_attn.kv_b_proj.weight", &[96, 32]);
            layer("self_attn.o_proj.weight", &[32, 32]);
            if i == 0 {
                layer("mlp.gate_proj.weight", &[64, 32]);
                layer("mlp.up_proj.weight", &[64, 32]);
                layer("mlp.down_proj.weight", &[32, 64]);
                continue;
            }
            if i == 2 {
                layer("eh_proj.weight", &[32, 64]);
                layer("enorm.weight", &[32]);
                layer("hnorm.weight", &[32]);
            }
            layer("mlp.gate.weight", &[8, 32]);
            if !v2 {
                layer("mlp.gate.e_score_correction_bias", &[8]);
            }
            layer("mlp.experts.gate_up_proj", &[8, 64, 32]);
            layer("mlp.experts.down_proj", &[8, 32, 32]);
            for key in ["gate", "up", "down"] {
                layer(&format!("mlp.shared_experts.{key}_proj.weight"), &[32, 32]);
            }
        }
        (c, t)
    }
    #[test]
    fn mla_compressed_cache_split_kv_and_router_contract() {
        for &(class, ty, arch) in MODELS {
            let (mut c, mut t) = fixture(class, ty);
            let p = crate::model::plan(&c, &t).unwrap();
            assert_eq!(p.arch, arch);
            assert!(matches!(
                p.metadata["deepseek2.attention.head_count_kv"],
                Value::U32(1)
            ));
            assert!(matches!(
                p.metadata["deepseek2.attention.key_length"],
                Value::U32(48)
            ));
            assert!(matches!(
                p.metadata["deepseek2.attention.value_length_mla"],
                Value::U32(16)
            ));
            for (part, key) in [("k", true), ("v", false)] {
                let w = p
                    .tensors
                    .iter()
                    .find(|w| w.dst == format!("blk.1.attn_{part}_b.weight"))
                    .unwrap();
                assert!(
                    matches!(w.transform,Transform::Mla{heads:2,nope:32,value:16,key:transpose} if transpose==key)
                );
            }
            c["n_group"] = json!(3);
            assert!(plan(&c, &t).is_err());
            c["n_group"] = json!(4);
            c["topk_group"] = json!(2);
            t.get_mut("model.layers.1.self_attn.kv_b_proj.weight")
                .unwrap()
                .shape[0] -= 1;
            assert!(plan(&c, &t).is_err());
        }
    }
}
