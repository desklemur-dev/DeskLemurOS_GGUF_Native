// SPDX-License-Identifier: MIT
// Copyright (c) 2026 desklemur-dev

//! HRM-Text shares two physical stacks across repeated cache slots.
//! The runtime stores the prefix-LM setting but only uses causal prefill.
use crate::{
    classic::{flag, number, positive},
    experts::Inventory,
    model::{rotary, Plan, Transform, Weight},
    source::Tensor,
    Value,
};
use anyhow::{bail, ensure, Result};
use serde_json::Value as Json;
use std::collections::BTreeMap;

pub const MODELS: &[(&str, &str, &str)] = &[("HrmTextForCausalLM", "hrm_text", "hrm_text")];

fn projections(
    inv: &mut Inventory,
    src: &str,
    dst: &str,
    merged: &str,
    names: &[(&str, &str)],
    rows: usize,
    width: usize,
) -> Result<()> {
    let packed = format!("{src}.{merged}_proj.weight");
    if inv.pending.contains_key(packed.as_str()) {
        inv.check(&packed, &[rows * names.len(), width])?;
        for (i, (_, target)) in names.iter().enumerate() {
            inv.weights.push(Weight {
                src: packed.clone(),
                dst: format!("{dst}.{target}.weight"),
                permute_heads: None,
                transform: Transform::SliceRows(i * rows, rows),
            });
        }
    } else {
        for (name, target) in names {
            inv.plain(
                &format!("{src}.{name}_proj.weight"),
                &format!("{dst}.{target}.weight"),
                &[rows, width],
            )?;
        }
    }
    Ok(())
}

pub fn plan(c: &Json, tensors: &BTreeMap<String, Tensor>) -> Result<Plan> {
    let arch = "hrm_text";
    let get = |key: &str| number(c, &[key], None);
    let n = if c["num_layers_per_stack"].is_null() {
        get("num_hidden_layers")?
    } else {
        get("num_layers_per_stack")?
    };
    let high = get("H_cycles")?;
    let low = get("L_cycles")?;
    ensure!(
        (1..=256).contains(&n) && (1..=256).contains(&high) && (1..512).contains(&low),
        "Invalid HRM schedule"
    );
    let slots = n * high * (1 + low);
    ensure!(slots <= 512, "HRM cache slot limit exceeded");
    if !c["num_layers_per_stack"].is_null() && !c["num_hidden_layers"].is_null() {
        let total = get("num_hidden_layers")?;
        ensure!(total == slots || total == n, "Conflicting HRM layer counts");
    }
    let h = get("hidden_size")?;
    let heads = get("num_attention_heads")?;
    let ff = get("intermediate_size")?;
    let vocab = get("vocab_size")?;
    let ctx = get("max_position_embeddings")?;
    ensure!(
        (1..=65536).contains(&h)
            && (1..=2048).contains(&heads)
            && number(c, &["num_key_value_heads"], Some(heads))? == heads
            && (1..=1_048_576).contains(&ff)
            && (1..=1_048_576).contains(&vocab)
            && ctx > 0,
        "Invalid HRM dimensions"
    );
    let dim = number(c, &["head_dim"], Some(h / heads))?;
    ensure!(
        (2..=4096).contains(&dim)
            && dim.is_multiple_of(2)
            && heads * dim == h
            && (c["hidden_act"].is_null() || c["hidden_act"] == "silu")
            && !flag(c, "attention_bias", false)?
            && !flag(c, "mlp_bias", false)?
            && c["sliding_window"].is_null(),
        "Unsupported HRM attention or MLP"
    );
    let scale = if c["embedding_scale"].is_null() {
        positive(&c["initializer_range"], 0.02)?.recip()
    } else {
        positive(&c["embedding_scale"], 1.)?
    };
    ensure!(scale.is_finite(), "Invalid HRM embedding scale");
    let mut metadata = BTreeMap::from([("general.architecture".into(), Value::Str(arch.into()))]);
    for (key, val) in [
        ("block_count", slots),
        ("context_length", ctx),
        ("vocab_size", vocab),
        ("embedding_length", h),
        ("feed_forward_length", ff),
        ("attention.head_count", heads),
        ("attention.head_count_kv", heads),
        ("attention.key_length", dim),
        ("attention.value_length", dim),
        ("rope.dimension_count", dim),
        ("hrm.layers_per_stack", n),
        ("hrm.h_cycles", high),
        ("hrm.l_cycles", low),
    ] {
        metadata.insert(format!("{arch}.{key}"), Value::U32(val as u32));
    }
    metadata.insert(
        format!("{arch}.hrm.prefix_lm"),
        Value::Bool(flag(c, "prefix_lm", false)?),
    );
    metadata.insert(
        format!("{arch}.attention.layer_norm_rms_epsilon"),
        Value::F32(positive(&c["rms_norm_eps"], 1e-6)?),
    );
    metadata.insert(format!("{arch}.embedding_scale"), Value::F32(scale));
    let rope_freqs = rotary(c, arch, dim as u32, &mut metadata)?;
    ensure!(rope_freqs.is_none(), "Unsupported HRM RoPE factors");
    let mut inv = Inventory {
        pending: tensors.iter().map(|(k, v)| (k.as_str(), v)).collect(),
        weights: Vec::new(),
    };
    inv.plain(
        "model.embed_tokens.weight",
        "token_embd.weight",
        &[vocab, h],
    )?;
    if tensors.contains_key("lm_head.weight") || !flag(c, "tie_word_embeddings", false)? {
        inv.plain("lm_head.weight", "output.weight", &[vocab, h])?;
    }
    inv.plain("model.z_L_init", "hrm.z_l_init", &[h])?;
    for (stack, base) in [("L", 0), ("H", n)] {
        for i in 0..n {
            let src = format!("model.{stack}_module.layers.{i}");
            let dst = format!("blk.{}", base + i);
            let attention = if tensors.contains_key(&format!("{src}.attn.gqkv_proj.weight"))
                || tensors.contains_key(&format!("{src}.attn.q_proj.weight"))
            {
                "attn"
            } else {
                "self_attn"
            };
            let attn = format!("{src}.{attention}");
            projections(
                &mut inv,
                &attn,
                &dst,
                "gqkv",
                &[
                    ("gate", "attn_gate"),
                    ("q", "attn_q"),
                    ("k", "attn_k"),
                    ("v", "attn_v"),
                ],
                h,
                h,
            )?;
            let output = if tensors.contains_key(&format!("{attn}.out_proj.weight")) {
                "out_proj"
            } else {
                "o_proj"
            };
            inv.plain(
                &format!("{attn}.{output}.weight"),
                &format!("{dst}.attn_output.weight"),
                &[h, h],
            )?;
            projections(
                &mut inv,
                &format!("{src}.mlp"),
                &dst,
                "gate_up",
                &[("gate", "ffn_gate"), ("up", "ffn_up")],
                ff,
                h,
            )?;
            inv.plain(
                &format!("{src}.mlp.down_proj.weight"),
                &format!("{dst}.ffn_down.weight"),
                &[h, ff],
            )?;
        }
    }
    if let Some(name) = inv.pending.keys().next() {
        bail!("Unexpected HRM tensor {name}");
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::source::Dtype;
    use serde_json::json;

    fn checkpoint() -> (Json, BTreeMap<String, Tensor>) {
        let c = json!({"architectures":["HrmTextForCausalLM"],"model_type":"hrm_text",
            "vocab_size":100, "num_hidden_layers":1,"num_attention_heads":2,"hidden_size":64,
            "intermediate_size":128,"H_cycles":2,"L_cycles":3,"prefix_lm":true,
            "embedding_scale":8.0,"max_position_embeddings":4096});
        let mut weights = BTreeMap::new();
        let mut add = |k: &str, shape: &[usize]| {
            weights.insert(
                k.into(),
                Tensor {
                    path: "model.safetensors".into(),
                    shape: shape.to_vec(),
                    offset: 0,
                    dtype: Dtype::F32,
                },
            );
        };
        add("model.embed_tokens.weight", &[100, 64]);
        add("lm_head.weight", &[100, 64]);
        add("model.z_L_init", &[64]);
        for stack in ["L", "H"] {
            let src = format!("model.{stack}_module.layers.0");
            add(&format!("{src}.attn.gqkv_proj.weight"), &[256, 64]);
            add(&format!("{src}.attn.o_proj.weight"), &[64, 64]);
            add(&format!("{src}.mlp.gate_up_proj.weight"), &[256, 64]);
            add(&format!("{src}.mlp.down_proj.weight"), &[64, 128]);
        }
        (c, weights)
    }

    #[test]
    fn hrm_slots_share_stacked_physical_weights() -> Result<()> {
        let (mut c, t) = checkpoint();
        let p = crate::model::plan(&c, &t)?;
        assert!(matches!(p.metadata["hrm_text.block_count"], Value::U32(8)));
        assert!(matches!(
            p.metadata["hrm_text.hrm.prefix_lm"],
            Value::Bool(true)
        ));
        assert_eq!(p.tensors.len(), 3 + 2 * 8);
        for (i, name) in ["gate", "q", "k", "v"].iter().enumerate() {
            let w = p
                .tensors
                .iter()
                .find(|w| w.dst == format!("blk.1.attn_{name}.weight"))
                .unwrap();
            assert_eq!(w.src, "model.H_module.layers.0.attn.gqkv_proj.weight");
            assert!(matches!(w.transform,Transform::SliceRows(first,64) if first==64*i));
        }
        c["num_layers_per_stack"] = json!(1);
        c["num_hidden_layers"] = json!(8);
        let expanded = plan(&c, &t)?;
        assert_eq!(expanded.tensors.len(), p.tensors.len());
        c["num_hidden_layers"] = json!(7);
        assert!(plan(&c, &t).is_err());
        c["num_hidden_layers"] = json!(1);
        c["H_cycles"] = json!(256);
        assert!(plan(&c, &t).is_err());
        Ok(())
    }

    #[test]
    fn hrm_allows_individual_projections_but_rejects_ambiguous_weights() -> Result<()> {
        let (c, mut t) = checkpoint();
        let src = "model.L_module.layers.0";
        let mut gate = t[&format!("{src}.attn.gqkv_proj.weight")].clone();
        gate.shape = vec![64, 64];
        for proj in ["gate", "q", "k", "v", "o"] {
            t.insert(format!("{src}.self_attn.{proj}_proj.weight"), gate.clone());
        }
        assert!(plan(&c, &t).is_err());
        t.remove(&format!("{src}.attn.gqkv_proj.weight"));
        t.remove(&format!("{src}.attn.o_proj.weight"));
        let p = plan(&c, &t)?;
        assert!(p.tensors.iter().any(
            |w| w.dst == "blk.0.attn_gate.weight" && matches!(w.transform, Transform::Identity)
        ));
        t.remove("model.z_L_init");
        assert!(plan(&c, &t).is_err());
        Ok(())
    }
}
