// SPDX-License-Identifier: MIT
// Copyright (c) 2026 desklemur-dev

//! Decoders with global NoPE and local rotary layers. Domyn Edge varies
//! the projection width by layer. Beam and Bienenelfe use sigmoid routing.
use crate::{
    classic::{flag, number, positive},
    experts::Inventory,
    model::Plan,
    source::Tensor,
    Value,
};
use anyhow::{bail, ensure, Context, Result};
use serde_json::Value as Json;
use std::collections::BTreeMap;

pub const MODELS: &[(&str, &str, &str)] = &[
    ("DomynEdgeForCausalLM", "domynedge", "domynedge"),
    ("BeamForCausalLM", "beam", "beam"),
    ("Bienenelfe1ForCausalLM", "bienenelfe1", "bienenelfe1"),
    ("Kolibri1ForCausalLM", "kolibri1", "bienenelfe1"),
];

fn list<'a>(c: &'a Json, key: &str, n: usize) -> Result<&'a [Json]> {
    c[key]
        .as_array()
        .filter(|v| v.len() == n)
        .map(Vec::as_slice)
        .with_context(|| format!("Expected {n} entries in {key}"))
}

struct Attention {
    local: Vec<bool>,
    global_dim: usize,
    local_dim: usize,
    window: usize,
}
fn attention(c: &Json, edge: bool, n: usize) -> Result<Attention> {
    let (key, yes, no) = if edge {
        ("position_layers", "rope", "nope")
    } else {
        ("layer_types", "sliding_attention", "full_attention")
    };
    let local = list(c, key, n)?
        .iter()
        .map(|s| match s.as_str() {
            Some(v) if v == yes => Ok(true),
            Some(v) if v == no => Ok(false),
            _ => bail!("Invalid {key} entry"),
        })
        .collect::<Result<Vec<_>>>()?;
    ensure!(local.contains(&true), "Missing sliding attention layer");
    let mut window = number(c, &["sliding_window"], Some(0))?;
    let mut dims = [0; 2];
    if edge {
        for (sw, size) in local.iter().zip(list(c, "head_sizes", n)?) {
            let dim = usize::try_from(size.as_u64().context("Invalid head size")?)?;
            let prev = &mut dims[*sw as usize];
            ensure!(
                dim > 0 && (*prev == 0 || *prev == dim),
                "Inconsistent head sizes"
            );
            *prev = dim;
        }
        if !c["layer_types"].is_null() {
            for (kind, &sw) in list(c, "layer_types", n)?.iter().zip(&local) {
                ensure!(
                    kind == if sw {
                        "sliding_attention"
                    } else {
                        "full_attention"
                    },
                    "Inconsistent attention schedules"
                );
            }
        }
        if !c["window_sizes"].is_null() {
            for (&sw, pair) in local.iter().zip(list(c, "window_sizes", n)?) {
                let pair = pair
                    .as_array()
                    .filter(|a| a.len() == 2)
                    .context("Invalid window pair")?;
                if sw {
                    let size = pair[0]
                        .as_u64()
                        .and_then(|v| u32::try_from(v).ok())
                        .and_then(|v| v.checked_add(1))
                        .context("Invalid local window")? as usize;
                    ensure!(
                        pair[1] == 0 && (window == 0 || window == size),
                        "Inconsistent local windows"
                    );
                    window = size;
                } else {
                    ensure!(pair[0] == -1, "Expected full attention");
                }
            }
        }
    } else {
        dims = [number(c, &["head_dim"], None)?; 2];
    }
    ensure!(
        window > 0
            && dims
                .iter()
                .all(|d| (2..=16384).contains(d) && d.is_multiple_of(2)),
        "Missing or invalid attention width or window"
    );
    Ok(Attention {
        local,
        global_dim: dims[0],
        local_dim: dims[1],
        window,
    })
}

fn theta(c: &Json) -> Result<f32> {
    let p = if c["rope_parameters"].is_null() {
        &c["rope_scaling"]
    } else {
        &c["rope_parameters"]
    };
    ensure!(
        (p.is_null() || p.is_object()) && p["full_attention"].is_null(),
        "Expected full attention without RoPE"
    );
    let local = if p["sliding_attention"].is_null() {
        p
    } else {
        &p["sliding_attention"]
    };
    ensure!(
        (local.is_null() || local.is_object())
            && ["type", "rope_type"]
                .iter()
                .all(|k| local[*k].is_null() || local[*k] == "default")
            && positive(&local["partial_rotary_factor"], 1.)? == 1.
            && positive(&c["partial_rotary_factor"], 1.)? == 1.,
        "Unsupported local rotary scaling"
    );
    positive(&local["rope_theta"], positive(&c["rope_theta"], 10000.)?)
}

fn prefix(c: &Json, n: usize) -> Result<usize> {
    let kinds = list(c, "mlp_layer_types", n)?;
    let start = kinds.iter().take_while(|s| *s == "dense").count();
    ensure!(
        kinds[start..].iter().all(|s| s == "sparse"),
        "Expected dense prefix followed by sparse layers"
    );
    Ok(start)
}

pub fn plan(c: &Json, tensors: &BTreeMap<String, Tensor>) -> Result<Plan> {
    let &(_, _, arch) = MODELS
        .iter()
        .find(|(_, k, _)| c["model_type"] == *k)
        .context("Unknown decoder")?;
    let edge = arch == "domynedge";
    let beam = arch == "beam";
    let bee = arch == "bienenelfe1";
    let size = |key: &str| -> Result<usize> {
        let n = number(c, &[key], None)?;
        ensure!(n > 0, "Expected positive {key}");
        Ok(n)
    };
    let vocab = size("vocab_size")?;
    let layers = size("num_hidden_layers")?;
    let h = size("hidden_size")?;
    let heads = size("num_attention_heads")?;
    let kv = size("num_key_value_heads")?;
    let ff = size(if bee {
        "moe_intermediate_size"
    } else {
        "intermediate_size"
    })?;
    ensure!(
        layers <= 512 && heads <= 4096 && h <= 65536 && heads.is_multiple_of(kv) && ff <= 1_048_576,
        "Invalid decoder dimensions"
    );
    ensure!(
        !flag(c, "attention_bias", false)?
            && !flag(c, "mlp_bias", false)?
            && (c["hidden_act"].is_null() || c["hidden_act"] == "silu"),
        "Unsupported bias or activation"
    );
    let attn = attention(c, edge, layers)?;
    let d = attn.global_dim;
    ensure!(
        heads * d.max(attn.local_dim) <= 1_048_576,
        "Excessive attention width"
    );
    let mut meta = BTreeMap::from([("general.architecture".into(), Value::Str(arch.into()))]);
    let mut set = |key: &str, v| {
        meta.insert(format!("{arch}.{key}"), v);
    };
    for (k, v) in [
        ("vocab_size", vocab),
        ("embedding_length", h),
        ("block_count", layers),
        ("context_length", size("max_position_embeddings")?),
        ("feed_forward_length", ff),
        ("attention.head_count", heads),
        ("attention.head_count_kv", kv),
        ("attention.key_length", d),
        ("attention.value_length", d),
        ("rope.dimension_count", d),
        ("attention.sliding_window", attn.window),
    ] {
        set(k, Value::U32(v as u32));
    }
    set(
        "attention.layer_norm_rms_epsilon",
        Value::F32(positive(&c["rms_norm_eps"], 1e-6)?),
    );
    set("rope.freq_base", Value::F32(theta(c)?));
    set(
        "attention.sliding_window_pattern",
        Value::Bools(attn.local.clone()),
    );
    let mut experts = 0;
    let mut expert_ff = 0;
    let mut shared_ff = 0;
    let mut dense = layers;
    if edge {
        set("attention.rope_pattern", Value::Bools(attn.local.clone()));
        for key in [
            "attention.key_length_swa",
            "attention.value_length_swa",
            "rope.dimension_count_swa",
        ] {
            set(key, Value::U32(attn.local_dim as u32));
        }
    } else {
        experts = number(c, &["num_experts", "num_local_experts"], None)?;
        let used = size("num_experts_per_tok")?;
        expert_ff = size("moe_intermediate_size")?;
        ensure!(
            experts <= 1024 && used <= experts && expert_ff <= 1_048_576,
            "Invalid expert dimensions"
        );
        set("expert_count", Value::U32(experts as u32));
        set("expert_used_count", Value::U32(used as u32));
        set("expert_feed_forward_length", Value::U32(expert_ff as u32));
        set("expert_gating_func", Value::U32(2));
        set(
            "expert_weights_norm",
            Value::Bool(flag(c, "norm_topk_prob", true)?),
        );
        if beam {
            dense = prefix(c, layers)?;
            set("leading_dense_block_count", Value::U32(dense as u32));
            ensure!(
                !c["routed_scaling_factor"].is_null(),
                "Missing routing scale"
            );
            set(
                "expert_weights_scale",
                Value::F32(positive(&c["routed_scaling_factor"], 1.)?),
            );
            set("attention.temperature_scale", Value::F32(0.1));
            set("attention.temperature_length", Value::U32(2048));
            if !c["final_logit_softcapping"].is_null() {
                set(
                    "final_logit_softcapping",
                    Value::F32(positive(&c["final_logit_softcapping"], 0.)?),
                );
            }
        } else {
            dense = 0;
            shared_ff = size("shared_expert_intermediate_size")?;
            ensure!(
                shared_ff <= 1_048_576
                    && number(c, &["num_dense_layers"], Some(0))? == 0
                    && positive(&c["route_scale"], 1.)? == 1.
                    && c["norm_topk_prob"].is_boolean(),
                "Invalid shared expert configuration"
            );
            set("expert_shared_count", Value::U32(1));
            set(
                "expert_shared_feed_forward_length",
                Value::U32(shared_ff as u32),
            );
        }
    }
    let mut inv = Inventory {
        pending: tensors.iter().map(|(s, t)| (s.as_str(), t)).collect(),
        weights: Vec::new(),
    };
    inv.plain(
        "model.embed_tokens.weight",
        "token_embd.weight",
        &[vocab, h],
    )?;
    inv.plain("model.norm.weight", "output_norm.weight", &[h])?;
    if bee || tensors.contains_key("lm_head.weight") || !flag(c, "tie_word_embeddings", false)? {
        inv.plain("lm_head.weight", "output.weight", &[vocab, h])?;
    }
    for (i, sw) in attn.local.into_iter().enumerate() {
        let src = format!("model.layers.{i}");
        let dst = format!("blk.{i}");
        let width = if sw { attn.local_dim } else { d };
        let q = heads * width;
        let k = kv * width;
        let attention = if edge { "attention" } else { "self_attn" };
        let ffn = if edge { "feedforward" } else { "mlp" };
        let select = |names: &[&str]| -> Result<String> {
            names
                .iter()
                .map(|name| format!("{src}.{name}"))
                .find(|key| tensors.contains_key(key))
                .with_context(|| format!("Missing {src} tensor {names:?}"))
        };
        for (names, target) in [
            (
                &[
                    "input_layernorm.weight",
                    "pre_attn_norm.weight",
                    "pre_attention_norm.weight",
                    "attn_norm.weight",
                ][..],
                "attn_norm",
            ),
            (
                &[
                    "post_attn_norm.weight",
                    "post_attention_norm.weight",
                    "post_self_attn_layernorm.weight",
                    "post_attention_layernorm.weight",
                ][..],
                "post_attention_norm",
            ),
            (
                &[
                    "pre_mlp_layernorm.weight",
                    "pre_feedforward_layernorm.weight",
                    "pre_feedforward_norm.weight",
                    "ffn_norm.weight",
                    "pre_ffn_norm.weight",
                    // A distinct post_attn_norm normalizes the attention
                    // output. Here post_attention_layernorm precedes the MLP.
                    "post_attention_layernorm.weight",
                ][..],
                "ffn_norm",
            ),
            (
                &[
                    "post_mlp_layernorm.weight",
                    "post_feedforward_layernorm.weight",
                    "post_feedforward_norm.weight",
                    "post_ffn_norm.weight",
                ][..],
                "post_ffw_norm",
            ),
        ] {
            let key = names
                .iter()
                .map(|name| format!("{src}.{name}"))
                .find(|key| inv.pending.contains_key(key.as_str()))
                .with_context(|| format!("Missing {target} in {src}"))?;
            inv.plain(&key, &format!("{dst}.{target}.weight"), &[h])?;
        }
        for (proj, name, shape) in [
            ("q", "q", [q, h]),
            ("k", "k", [k, h]),
            ("v", "v", [k, h]),
            ("o", "output", [h, q]),
        ] {
            inv.plain(
                &format!("{src}.{attention}.{proj}_proj.weight"),
                &format!("{dst}.attn_{name}.weight"),
                &shape,
            )?;
        }
        for part in if edge { &["k"][..] } else { &["q", "k"][..] } {
            inv.plain(
                &format!("{src}.{attention}.{part}_norm.weight"),
                &format!("{dst}.attn_{part}_norm.weight"),
                &[width],
            )?;
        }
        if beam {
            inv.plain(
                &format!("{src}.self_attn.gate_proj.weight"),
                &format!("{dst}.attn_gate.weight"),
                &[q, h],
            )?;
            inv.plain(
                &select(&["self_attn.gate_bias", "self_attn.gate_proj.bias"])?,
                &format!("{dst}.attn_gate.bias"),
                &[heads],
            )?;
        }
        if i < dense {
            inv.mlp(&format!("{src}.{ffn}"), &dst, "", ff, h)?;
        } else {
            inv.plain(
                &select(&[
                    "mlp.gate.weight",
                    "mlp.router.gate.weight",
                    "mlp.router.weight",
                    "moe.gate.weight",
                ])?,
                &format!("{dst}.ffn_gate_inp.weight"),
                &[experts, h],
            )?;
            let bias = if beam {
                select(&["mlp.gate.e_score_correction.bias"])?
            } else {
                select(&[
                    "mlp.expert_bias",
                    "moe.router.expert_bias",
                    "mlp.router.expert_bias",
                ])?
            };
            inv.plain(&bias, &format!("{dst}.exp_probs_b.bias"), &[experts])?;
            inv.routed(&format!("{src}.mlp"), &dst, experts, expert_ff, h)?;
            if bee {
                let shared =
                    if tensors.contains_key(&format!("{src}.mlp.shared_expert.gate_proj.weight")) {
                        "shared_expert"
                    } else {
                        "shared_experts"
                    };
                inv.mlp(&format!("{src}.mlp.{shared}"), &dst, "_shexp", shared_ff, h)?;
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
        metadata: meta,
        vocab,
        tensors: inv.weights,
        rope_freqs: None,
        longrope: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn domyn_projects_its_two_head_sizes_without_sharing_rotary_width() {
        let c = json!({
            "position_layers":["nope","rope","rope"],"head_sizes":[256,64,64],
            "window_sizes":[[-1,0],[1024,0],[1024,0]]
        });
        let a = attention(&c, true, 3).unwrap();
        assert_eq!((a.global_dim, a.local_dim, a.window), (256, 64, 1025));
        assert_eq!(a.local, [false, true, true]);
        for (key, value) in [
            ("sliding_window", json!(1024)),
            ("head_sizes", json!([256, 64, 32])),
            ("head_sizes", json!([256, 63, 63])),
            ("position_layers", json!(["nope", "rope"])),
            ("position_layers", json!(["rope", "rope", "rope"])),
        ] {
            let mut changed = c.clone();
            changed[key] = value;
            assert!(attention(&changed, true, 3).is_err());
        }
    }

    #[test]
    fn beam_mlp_prefix_and_local_only_rope() {
        let mut c = json!({
            "mlp_layer_types":["dense","sparse","sparse"],
            "rope_parameters":{"full_attention":null,"sliding_attention":{"rope_theta":8192.0}}
        });
        assert_eq!(prefix(&c, 3).unwrap(), 1);
        assert_eq!(theta(&c).unwrap(), 8192.);
        c["mlp_layer_types"][2] = json!("dense");
        assert!(prefix(&c, 3).is_err());
        c["rope_parameters"]["full_attention"] = json!({"rope_theta":8192});
        assert!(theta(&c).is_err());
        c["rope_parameters"]["full_attention"] = Json::Null;
        c["rope_parameters"]["sliding_attention"]["rope_type"] = json!("linear");
        assert!(theta(&c).is_err());
    }
}
