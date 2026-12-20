// SPDX-License-Identifier: MIT
// Copyright (c) 2026 desklemur-dev

//! Liquid LFM2 and LFM3 causal text models. The short-convolution schedule and the
//! dense/expert schedule are independent. A zero KV head count selects conv.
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
    ("Lfm3ForCausalLM", "lfm3", "lfm3"),
    ("Lfm2ForCausalLM", "lfm2", "lfm2"),
    ("LFM2ForCausalLM", "lfm2", "lfm2"),
    ("Lfm2MoeForCausalLM", "lfm2_moe", "lfm2moe"),
];

fn dense_width(c: &Json) -> Result<usize> {
    let mut ff = number(c, &["intermediate_size", "block_ff_dim"], None)?;
    ensure!((1..=1_048_576).contains(&ff), "Invalid dense FFN size");
    if flag(c, "block_auto_adjust_ff_dim", false)? {
        let factor = if c["block_ffn_dim_multiplier"].is_null() {
            1.
        } else {
            c["block_ffn_dim_multiplier"]
                .as_f64()
                .context("Invalid FFN multiplier")?
        };
        let multiple = number(c, &["block_multiple_of"], None)?;
        let scaled = ((ff * 2 / 3) as f64 * factor) as usize;
        ensure!(
            (1..=1_048_576).contains(&scaled) && (1..=65536).contains(&multiple),
            "Invalid FFN scaling"
        );
        ff = scaled.div_ceil(multiple) * multiple;
    }
    Ok(ff)
}

fn kv_schedule(c: &Json, layers: usize, kv: usize) -> Result<Vec<u32>> {
    let types = c["layer_types"]
        .as_array()
        .context("Missing Liquid layer types")?;
    ensure!(types.len() == layers, "Inconsistent layer count");
    let counts = types
        .iter()
        .map(|t| match t.as_str() {
            Some("conv") => Ok(0),
            Some("sliding_attention") if c["model_type"] == "lfm3" => Ok(kv as u32),
            Some("full_attention") => Ok(kv as u32),
            _ => bail!("Unrecognized Liquid operator {t}"),
        })
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        counts.contains(&0) && counts.contains(&(kv as u32)),
        "Expected hybrid Liquid schedule"
    );
    Ok(counts)
}

// Full-attention layers use a partial rotary span. The pinned loader reads
// a per-pair divisor for those layers, while local layers rotate all pairs.
fn lfm3_rope(c: &Json, d: usize, meta: &mut BTreeMap<String, Value>) -> Result<Vec<f32>> {
    let layers = c["layer_types"]
        .as_array()
        .context("Missing LFM3 schedule")?;
    let mask: Vec<bool> = layers.iter().map(|t| t == "sliding_attention").collect();
    ensure!(
        mask.contains(&true) && layers.iter().any(|t| t == "full_attention"),
        "LFM3 needs full and sliding attention"
    );
    let params = &c["rope_parameters"];
    let full = &params["full_attention"];
    let local = &params["sliding_attention"];
    for r in [full, local] {
        ensure!(
            r.is_object()
                && r["rope_theta"].is_number()
                && (r["rope_type"].is_null() || r["rope_type"] == "default"),
            "Unsupported LFM3 rotary parameters"
        );
    }
    let partial = positive(&full["partial_rotary_factor"], 1.)?;
    let pairs = (partial * d as f32) as usize / 2;
    ensure!(
        partial <= 1. && pairs > 0 && positive(&local["partial_rotary_factor"], 1.)? == 1.,
        "Invalid LFM3 rotary span"
    );
    let mut freqs = vec![1.; d / 2];
    freqs[pairs..].fill(1e30);
    meta.insert(
        "lfm3.attention.sliding_window_pattern".into(),
        Value::Bools(mask),
    );
    meta.insert(
        "lfm3.rope.freq_base".into(),
        Value::F32(positive(&full["rope_theta"], 0.)?),
    );
    meta.insert(
        "lfm3.rope.freq_base_swa".into(),
        Value::F32(positive(&local["rope_theta"], 0.)?),
    );
    Ok(freqs)
}

pub fn plan(c: &Json, tensors: &BTreeMap<String, Tensor>) -> Result<Plan> {
    let &(_, _, arch) = MODELS
        .iter()
        .find(|(_, ty, _)| c["model_type"] == *ty)
        .context("Unknown Liquid architecture")?;
    let moe = arch == "lfm2moe";
    let third = arch == "lfm3";
    let sandwich = third && flag(c, "use_sandwich_norm", true)?;
    ensure!(
        c["conv_bias"] != true
            && c["use_pos_enc"] != false
            && c["block_use_swiglu"] != false
            && c["attention_bias"] != true
            && (c["hidden_act"].is_null() || c["hidden_act"] == "silu"),
        "Unsupported Liquid convolution, rotary, activation or bias configuration"
    );
    let h = number(c, &["hidden_size", "block_dim", "conv_dim"], None)?;
    let n = number(c, &["num_hidden_layers"], None)?;
    let v = number(c, &["vocab_size"], None)?;
    let heads = number(c, &["num_attention_heads", "num_heads"], None)?;
    let kv = number(c, &["num_key_value_heads"], None)?;
    let cache = number(c, &["conv_L_cache"], None)?;
    let ctx = number(c, &["max_position_embeddings"], None)?;
    ensure!(
        (1..=65536).contains(&h)
            && (1..=512).contains(&n)
            && (1..=1_048_576).contains(&v)
            && ctx > 0,
        "Invalid Liquid model dimensions"
    );
    ensure!(
        (2..=4096).contains(&cache)
            && heads > 0
            && kv > 0
            && heads <= 65536
            && (third || h.is_multiple_of(heads))
            && heads.is_multiple_of(kv),
        "Invalid Liquid attention or short-convolution width"
    );
    let d = number(c, &["head_dim"], Some(h / heads))?;
    ensure!(
        d > 0 && d.is_multiple_of(2) && d <= 16384 && (third || d == h / heads),
        "Unsupported Liquid attention width"
    );
    let ff = dense_width(c)?;
    let schedule = kv_schedule(c, n, kv)?;
    let eps = positive(&c["norm_eps"], positive(&c["rms_norm_eps"], 1e-5)?)?;
    ensure!(
        positive(&c["block_norm_eps"], eps)? == eps,
        "Inconsistent RMS norm epsilon"
    );
    let mut meta = BTreeMap::from([("general.architecture".into(), Value::Str(arch.into()))]);
    let mut set = |key: &str, val| {
        meta.insert(format!("{arch}.{key}"), val);
    };
    for (key, num) in [
        ("block_count", n),
        ("context_length", ctx),
        ("embedding_length", h),
        ("vocab_size", v),
        ("feed_forward_length", ff),
        ("attention.head_count", heads),
        ("attention.key_length", d),
        ("attention.value_length", d),
        ("shortconv.l_cache", cache),
        ("rope.dimension_count", d),
    ] {
        set(key, Value::U32(num as u32));
    }
    set("attention.head_count_kv", Value::U32s(schedule.clone()));
    set("attention.layer_norm_rms_epsilon", Value::F32(eps));
    let window = number(c, &["sliding_window"], Some(0))?;
    if window > 0 {
        ensure!(!moe && window <= ctx, "Unsupported Liquid sliding window");
        set("attention.sliding_window", Value::U32(window as u32));
    }
    let (dense, count, exp) = if moe {
        let dense = number(c, &["num_dense_layers"], None)?;
        let count = number(c, &["num_experts", "num_local_experts"], None)?;
        let used = number(c, &["num_experts_per_tok"], None)?;
        let exp = number(c, &["moe_intermediate_size"], None)?;
        ensure!(
            dense < n
                && (1..=1024).contains(&count)
                && (1..=count).contains(&used)
                && (1..=1_048_576).contains(&exp),
            "Invalid Liquid expert configuration"
        );
        ensure!(
            flag(c, "norm_topk_prob", true)?
                && flag(c, "use_expert_bias", true)?
                && (c["scoring_func"].is_null() || c["scoring_func"] == "sigmoid"),
            "LFM2 requires normalized sigmoid routing with expert bias"
        );
        for (key, num) in [
            ("leading_dense_block_count", dense),
            ("expert_count", count),
            ("expert_used_count", used),
            ("expert_feed_forward_length", exp),
            ("expert_gating_func", 2),
        ] {
            set(key, Value::U32(num as u32));
        }
        set(
            "expert_weights_scale",
            Value::F32(positive(&c["routed_scaling_factor"], 1.)?),
        );
        set("expert_weights_norm", Value::Bool(true));
        (dense, count, exp)
    } else {
        ensure!(
            c["num_experts"].is_null() && c["num_local_experts"].is_null(),
            "Unexpected Liquid experts"
        );
        (n, 0, 0)
    };
    let rope_freqs = if third {
        ensure!(window > 0, "LFM3 needs a sliding window");
        Some(lfm3_rope(c, d, &mut meta)?)
    } else {
        let freqs = rotary(c, arch, d as u32, &mut meta)?;
        ensure!(freqs.is_none(), "Unsupported Liquid rotary factors");
        freqs
    };
    let mut inv = Inventory {
        pending: tensors.iter().map(|(s, t)| (s.as_str(), t)).collect(),
        weights: Vec::with_capacity(tensors.len()),
    };
    inv.plain("model.embed_tokens.weight", "token_embd.weight", &[v, h])?;
    inv.plain(
        "model.embedding_norm.weight",
        if third {
            "output_norm.weight"
        } else {
            "token_embd_norm.weight"
        },
        &[h],
    )?;
    if tensors.contains_key("lm_head.weight") {
        inv.plain("lm_head.weight", "output.weight", &[v, h])?;
    } else {
        ensure!(
            flag(c, "tie_word_embeddings", flag(c, "tie_embedding", true)?)?,
            "Missing untied Liquid output"
        );
    }
    if tensors.contains_key("model.rotary_emb.inv_freq") {
        inv.check("model.rotary_emb.inv_freq", &[d / 2])?;
    }
    for (i, heads_kv) in schedule.into_iter().enumerate() {
        let src = format!("model.layers.{i}");
        let dst = format!("blk.{i}");
        let mut map = |name: &str, to: &str, shape: &[usize]| {
            inv.plain(
                &format!("{src}.{name}.weight"),
                &format!("{dst}.{to}.weight"),
                shape,
            )
        };
        map("operator_norm", "attn_norm", &[h])?;
        map("ffn_norm", "ffn_norm", &[h])?;
        if sandwich {
            map("post_operator_norm", "post_attention_norm", &[h])?;
            map("post_ffn_norm", "post_ffw_norm", &[h])?;
        }
        if heads_kv == 0 {
            map("conv.in_proj", "shortconv.in_proj", &[3 * h, h])?;
            map("conv.out_proj", "shortconv.out_proj", &[h, h])?;
            inv.add(
                &format!("{src}.conv.conv.weight"),
                &format!("{dst}.shortconv.conv.weight"),
                &[h, 1, cache],
                None,
                Transform::ReshapeF32(vec![h, cache]),
            )?;
        } else {
            for (proj, rows) in [("q", heads * d), ("k", kv * d), ("v", kv * d)] {
                map(
                    &format!("self_attn.{proj}_proj"),
                    &format!("attn_{proj}"),
                    &[rows, h],
                )?;
            }
            if third {
                map("self_attn.gate_proj", "attn_gate", &[heads, h])?;
            }
            let proj = if third && tensors.contains_key(&format!("{src}.self_attn.o_proj.weight")) {
                "self_attn.o_proj"
            } else {
                "self_attn.out_proj"
            };
            map(proj, "attn_output", &[h, heads * d])?;
            for proj in ["q", "k"] {
                let stem = format!("self_attn.{proj}_layernorm");
                let name = if tensors.contains_key(&format!("{src}.{stem}.weight")) {
                    stem
                } else {
                    format!("self_attn.{proj}_norm")
                };
                map(&name, &format!("attn_{proj}_norm"), &[d])?;
            }
        }
        let mlp = format!("{src}.feed_forward");
        if i < dense {
            for (name, proj, rows, cols) in [
                ("w1", "gate", ff, h),
                ("w2", "down", h, ff),
                ("w3", "up", ff, h),
            ] {
                inv.plain(
                    &format!("{mlp}.{name}.weight"),
                    &format!("{dst}.ffn_{proj}.weight"),
                    &[rows, cols],
                )?;
            }
        } else {
            inv.add(
                &format!("{mlp}.gate.weight"),
                &format!("{dst}.ffn_gate_inp.weight"),
                &[count, h],
                None,
                Transform::F32,
            )?;
            inv.plain(
                &format!("{mlp}.expert_bias"),
                &format!("{dst}.exp_probs_b.bias"),
                &[count],
            )?;
            inv.routed(&mlp, &dst, count, exp, h)?;
        }
    }
    if let Some(name) = inv.pending.keys().next() {
        bail!("Unexpected {arch} tensor {name}");
    }
    Ok(Plan {
        arch: arch.into(),
        metadata: meta,
        tensors: inv.weights,
        vocab: v,
        rope_freqs,
        longrope: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::source::Dtype;
    use serde_json::json;

    #[test]
    fn lfm3_keeps_global_and_local_rotations_separate() {
        let mut c = json!({"model_type":"lfm3","layer_types":["conv","sliding_attention","full_attention"],
            "rope_parameters":{"full_attention":{"rope_theta":1000000.0,"partial_rotary_factor":0.5},"sliding_attention":{"rope_theta":10000.0}}});
        let mut meta = BTreeMap::new();
        assert_eq!(kv_schedule(&c, 3, 2).unwrap(), [0, 2, 2]);
        assert_eq!(lfm3_rope(&c, 8, &mut meta).unwrap(), [1., 1., 1e30, 1e30]);
        assert!(
            matches!(&meta["lfm3.attention.sliding_window_pattern"],Value::Bools(v) if v==&[false,true,false])
        );
        c["rope_parameters"]["sliding_attention"]["partial_rotary_factor"] = json!(0.5);
        assert!(lfm3_rope(&c, 8, &mut meta).is_err());
        c["rope_parameters"]["sliding_attention"]["partial_rotary_factor"] = json!(1.0);
        c["layer_types"][1] = json!("full_attention");
        assert!(lfm3_rope(&c, 8, &mut meta).is_err());
    }

    #[test]
    fn adjusted_width_and_layer_selection() {
        let mut c = json!({"block_ff_dim":6656,"block_auto_adjust_ff_dim":true,"block_multiple_of":256,
            "layer_types":["conv","full_attention","conv"]});
        assert_eq!(dense_width(&c).unwrap(), 4608);
        assert_eq!(kv_schedule(&c, 3, 8).unwrap(), [0, 8, 0]);
        assert!(kv_schedule(&c, 2, 8).is_err());
        c["block_multiple_of"] = json!(0);
        c["layer_types"][2] = json!("unknown");
        assert!(dense_width(&c).is_err());
        assert!(kv_schedule(&c, 3, 8).is_err());
    }

    #[test]
    fn dense_and_routed_convolutions_preserve_their_own_layouts() {
        for kind in ["lfm2", "lfm2_moe"] {
            let moe = kind == "lfm2_moe";
            let mut cfg = json!({"model_type":kind,"num_hidden_layers":2,"hidden_size":32,
                "num_attention_heads":4,"num_key_value_heads":2,"conv_L_cache":3,
                "layer_types":["full_attention","conv"],"intermediate_size":64,
                "vocab_size":128,"max_position_embeddings":256});
            let mut t = BTreeMap::new();
            let mut add = |name: &str, shape: &[usize]| {
                t.insert(
                    name.to_owned(),
                    Tensor {
                        path: Default::default(),
                        offset: 0,
                        shape: shape.into(),
                        dtype: Dtype::F32,
                    },
                );
            };
            add("model.embed_tokens.weight", &[128, 32]);
            add("model.embedding_norm.weight", &[32]);
            for norm in ["operator_norm", "ffn_norm"] {
                for i in 0..2 {
                    add(&format!("model.layers.{i}.{norm}.weight"), &[32]);
                }
            }
            for (proj, rows) in [("q", 32), ("k", 16), ("v", 16), ("out", 32)] {
                add(
                    &format!("model.layers.0.self_attn.{proj}_proj.weight"),
                    &[rows, 32],
                );
            }
            for name in ["q_layernorm", "k_layernorm"] {
                add(&format!("model.layers.0.self_attn.{name}.weight"), &[8]);
            }
            add("model.layers.1.conv.in_proj.weight", &[96, 32]);
            add("model.layers.1.conv.out_proj.weight", &[32, 32]);
            add("model.layers.1.conv.conv.weight", &[32, 1, 3]);
            if moe {
                cfg["num_dense_layers"] = json!(1);
                cfg["num_experts"] = json!(3);
                cfg["num_experts_per_tok"] = json!(2);
                cfg["moe_intermediate_size"] = json!(24);
                add("model.layers.1.feed_forward.gate.weight", &[3, 32]);
                add("model.layers.1.feed_forward.expert_bias", &[3]);
                add(
                    "model.layers.1.feed_forward.experts.gate_up_proj",
                    &[3, 48, 32],
                );
                add(
                    "model.layers.1.feed_forward.experts.down_proj",
                    &[3, 32, 24],
                );
            }
            for i in 0..(if moe { 1 } else { 2 }) {
                for (name, rows, cols) in [("w1", 64, 32), ("w2", 32, 64), ("w3", 64, 32)] {
                    add(
                        &format!("model.layers.{i}.feed_forward.{name}.weight"),
                        &[rows, cols],
                    );
                }
            }
            let p = plan(&cfg, &t).unwrap();
            assert!(p
                .tensors
                .iter()
                .any(|w| w.dst == "blk.1.shortconv.conv.weight"
                    && matches!(&w.transform,Transform::ReshapeF32(d) if d==&[32,3])));
            assert_eq!(
                p.tensors
                    .iter()
                    .any(|w| w.dst == "blk.1.ffn_gate_exps.weight"),
                moe
            );
            t.get_mut("model.layers.1.conv.conv.weight").unwrap().shape = vec![32, 3, 1];
            assert!(plan(&cfg, &t).is_err());
        }
    }
}
