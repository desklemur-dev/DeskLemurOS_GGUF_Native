// SPDX-License-Identifier: MIT
// Copyright (c) 2026 desklemur-dev

//! Sliding-window decoders with independently sized attention projections.
//! Flint selects RoPE per block. Ricursive only rotates local attention.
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
    ("FlintForCausalLM", "flint", "flint"),
    ("RicursiveForCausalLM", "ricursive", "ricursive"),
];

fn size(c: &Json, key: &str) -> Result<usize> {
    let n = number(c, &[key], None)?;
    ensure!(n > 0, "Invalid {key}");
    Ok(n)
}

fn patterns(c: &Json, n: usize, flint: bool) -> Result<(Vec<bool>, Vec<bool>)> {
    let local = if !flint && c["layer_types"].is_null() {
        (0..n).map(|i| i % 5 != 4).collect::<Vec<_>>()
    } else {
        let kinds = c["layer_types"]
            .as_array()
            .context("Expected attention types")?;
        ensure!(kinds.len() == n, "Missing layer types");
        kinds
            .iter()
            .map(|v| match v.as_str() {
                Some("sliding_attention") => Ok(true),
                Some("full_attention") => Ok(false),
                _ => bail!("Unknown attention type"),
            })
            .collect::<Result<Vec<_>>>()?
    };
    ensure!(
        local.contains(&true),
        "A sliding attention layer is required"
    );
    let rotate = if flint {
        let mut rotate = vec![true; n];
        for layer in c["no_rope_layer_indices"]
            .as_array()
            .context("Expected no_rope_layer_indices")?
        {
            let i = usize::try_from(layer.as_u64().context("Invalid layer index")?)?;
            ensure!(i < n && rotate[i], "Duplicate or invalid layer index");
            rotate[i] = false;
        }
        rotate
    } else {
        local.clone()
    };
    Ok((local, rotate))
}

struct Routing {
    dense: usize,
    experts: usize,
    width: usize,
    shared: usize,
    bias: bool,
}

impl Routing {
    fn read(c: &Json, n: usize, m: &mut BTreeMap<String, Value>) -> Result<Self> {
        let prefix = c["mlp_only_layers"]
            .as_array()
            .context("Expected dense layer list")?;
        let dense = prefix.len();
        ensure!(
            dense < n
                && prefix
                    .iter()
                    .enumerate()
                    .all(|(i, l)| l.as_u64() == Some(i as u64))
                && number(c, &["decoder_sparse_step"], Some(1))? == 1,
            "Expected a dense prefix followed by routed layers"
        );
        let experts = number(c, &["num_experts", "num_local_experts"], None)?;
        let used = size(c, "num_experts_per_tok")?;
        let width = size(c, "moe_intermediate_size")?;
        let shared = size(c, "shared_expert_intermediate_size")?;
        ensure!(
            (2..=1024).contains(&experts) && used <= experts && shared.is_multiple_of(width),
            "Invalid Flint expert counts or widths"
        );
        let gating = match c["router_score_function"].as_str() {
            Some("sigmoid") => 2,
            Some("softmax") => 1,
            _ => bail!("Unsupported Flint router function"),
        };
        ensure!(
            (c["softmax_type"].is_null() || c["softmax_type"] == "learnable")
                && positive(&c["routed_scaling_factor"], 1.)? == 1.,
            "Unsupported Flint attention or expert scale"
        );
        for (key, val) in [
            ("leading_dense_block_count", dense),
            ("expert_count", experts),
            ("expert_used_count", used),
            ("expert_feed_forward_length", width),
            ("expert_shared_feed_forward_length", shared),
            ("expert_shared_count", shared / width),
            ("expert_gating_func", gating),
        ] {
            m.insert(format!("flint.{key}"), Value::U32(val.try_into()?));
        }
        m.insert(
            "flint.expert_weights_norm".into(),
            Value::Bool(
                c["norm_topk_prob"]
                    .as_bool()
                    .context("Expected norm_topk_prob")?,
            ),
        );
        m.insert("flint.expert_weights_scale".into(), Value::F32(1.));
        Ok(Self {
            dense,
            experts,
            width,
            shared,
            bias: flag(c, "router_expert_bias", false)?,
        })
    }
    fn map(&self, inv: &mut Inventory<'_>, src: &str, dst: &str, h: usize) -> Result<()> {
        inv.add(
            &format!("{src}.gate.weight"),
            &format!("{dst}.ffn_gate_inp.weight"),
            &[self.experts, h],
            None,
            Transform::F32,
        )?;
        let bias = format!("{src}.gate.expert_bias");
        if self.bias {
            inv.plain(&bias, &format!("{dst}.exp_probs_b.bias"), &[self.experts])?;
        } else if inv.pending.contains_key(bias.as_str()) {
            inv.check(&bias, &[self.experts])?;
        }
        inv.routed(src, dst, self.experts, self.width, h)?;
        inv.mlp(
            &format!("{src}.shared_expert"),
            dst,
            "_shexp",
            self.shared,
            h,
        )
    }
}

pub fn plan(c: &Json, tensors: &BTreeMap<String, Tensor>) -> Result<Plan> {
    let arch = c["model_type"].as_str().context("Expected model type")?;
    let flint = arch == "flint";
    ensure!(flint || arch == "ricursive", "Unsupported architecture");
    let h = size(c, "hidden_size")?;
    let vocab = size(c, "vocab_size")?;
    let n = size(c, "num_hidden_layers")?;
    let ff = size(c, "intermediate_size")?;
    let heads = size(c, "num_attention_heads")?;
    let kv = size(c, "num_key_value_heads")?;
    let d = size(c, "head_dim")?;
    ensure!(
        n <= 512 && heads <= 4096 && heads.is_multiple_of(kv) && d.is_multiple_of(2) && d <= 16384,
        "Invalid attention dimensions"
    );
    let q = heads * d;
    let k = kv * d;
    ensure!(
        (c["hidden_act"].is_null() || c["hidden_act"] == "silu")
            && !flag(c, "attention_bias", false)?
            && !flag(c, "mlp_bias", false)?
            && flag(c, "use_sliding_window", true)?,
        "Unsupported attention or activation"
    );
    let (swa, rotate) = patterns(c, n, flint)?;
    let mut m = BTreeMap::from([("general.architecture".into(), Value::Str(arch.into()))]);
    for (key, val) in [
        ("vocab_size", vocab),
        ("context_length", size(c, "max_position_embeddings")?),
        ("embedding_length", h),
        ("feed_forward_length", ff),
        ("block_count", n),
        ("attention.head_count", heads),
        ("attention.head_count_kv", kv),
        ("attention.key_length", d),
        ("attention.value_length", d),
        ("rope.dimension_count", d),
        ("attention.sliding_window", size(c, "sliding_window")?),
    ] {
        m.insert(format!("{arch}.{key}"), Value::U32(val.try_into()?));
    }
    m.insert(
        format!("{arch}.attention.layer_norm_rms_epsilon"),
        Value::F32(positive(&c["rms_norm_eps"], 1e-6)?),
    );
    m.insert(
        format!("{arch}.attention.sliding_window_pattern"),
        Value::Bools(swa),
    );
    m.insert(
        format!("{arch}.attention.rope_pattern"),
        Value::Bools(rotate),
    );
    let rope_freqs = rotary(c, arch, d as u32, &mut m)?;
    let route = if flint {
        Some(Routing::read(c, n, &mut m)?)
    } else {
        if !c["embed_scale"].is_null() {
            m.insert(
                "ricursive.embedding_scale".into(),
                Value::F32(positive(&c["embed_scale"], 1.)?),
            );
        }
        if !c["ffn_clamp_threshold"].is_null() {
            let clamp = c["ffn_clamp_threshold"].as_f64().context("Invalid clamp")? as f32;
            ensure!(
                clamp.is_finite() && clamp >= 0.,
                "Expected a non-negative clamp"
            );
            m.insert(
                "ricursive.swiglu_clamp".into(),
                Value::Floats(vec![clamp; n]),
            );
        }
        None
    };
    let gated = !flint && flag(c, "use_gated_attention", true)?;
    let valres = !flint && flag(c, "use_valres", false)?;
    let mut inv = Inventory {
        pending: tensors.iter().map(|(key, t)| (key.as_str(), t)).collect(),
        weights: Vec::with_capacity(tensors.len()),
    };
    let emb = "model.embed_tokens.weight";
    inv.plain(emb, "token_embd.weight", &[vocab, h])?;
    inv.plain("model.norm.weight", "output_norm.weight", &[h])?;
    if flag(c, "tie_word_embeddings", false)? {
        if tensors.contains_key("lm_head.weight") {
            inv.check("lm_head.weight", &[vocab, h])?;
        }
        if flint {
            inv.weights.push(crate::model::Weight {
                src: emb.into(),
                dst: "output.weight".into(),
                transform: Transform::Identity,
                permute_heads: None,
            });
        }
    } else {
        inv.plain("lm_head.weight", "output.weight", &[vocab, h])?;
    }
    for i in 0..n {
        let src = format!("model.layers.{i}");
        let dst = format!("blk.{i}");
        let mut add = |name: &str, output: &str, shape: &[usize]| {
            inv.plain(
                &format!("{src}.{name}.weight"),
                &format!("{dst}.{output}.weight"),
                shape,
            )
        };
        add("input_layernorm", "attn_norm", &[h])?;
        add("self_attn.q_proj", "attn_q", &[q, h])?;
        add("self_attn.k_proj", "attn_k", &[k, h])?;
        add("self_attn.v_proj", "attn_v", &[k, h])?;
        add("self_attn.o_proj", "attn_output", &[h, q])?;
        add("self_attn.q_norm", "attn_q_norm", &[d])?;
        add("self_attn.k_norm", "attn_k_norm", &[d])?;
        if flint {
            add("post_attention_layernorm", "ffn_norm", &[h])?;
            inv.add(
                &format!("{src}.self_attn.softmax_offset"),
                &format!("{dst}.attn_sinks.weight"),
                &[heads],
                None,
                Transform::F32,
            )?;
        } else {
            add("post_attention_layernorm", "post_attention_norm", &[h])?;
            add("pre_feedforward_layernorm", "ffn_norm", &[h])?;
            add("post_feedforward_layernorm", "post_ffw_norm", &[h])?;
            if gated {
                add("self_attn.g_proj", "attn_gate", &[q, h])?;
            }
            if valres {
                let lambda = format!("{src}.self_attn.value_res_lambda");
                let shape = &tensors
                    .get(&lambda)
                    .context("Missing value residual")?
                    .shape;
                ensure!(
                    shape.is_empty() || shape == &[1],
                    "Expected a scalar value residual"
                );
                inv.add(
                    &lambda,
                    &format!("{dst}.attn_vres_lambda.weight"),
                    shape,
                    None,
                    Transform::ReshapeF32(vec![1]),
                )?;
            }
        }
        let block = format!("{src}.mlp");
        if let Some(r) = route.as_ref().filter(|r| i >= r.dense) {
            r.map(&mut inv, &block, &dst, h)?;
        } else {
            inv.mlp(&block, &dst, "", ff, h)?;
        }
    }
    if let Some(name) = inv.pending.keys().next() {
        bail!("Unexpected {arch} tensor {name}");
    }
    Ok(Plan {
        arch: arch.into(),
        metadata: m,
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
    fn fixture(flint: bool) -> (Json, BTreeMap<String, Tensor>) {
        let (class, kind, _) = MODELS[usize::from(!flint)];
        let mut c = json!({"model_type":kind,"architectures":[class],"vocab_size":128,"hidden_size":32,"intermediate_size":96,"num_hidden_layers":2,"max_position_embeddings":512,"head_dim":16,"num_attention_heads":4,"num_key_value_heads":2,"sliding_window":32,"layer_types":["full_attention","sliding_attention"],"tie_word_embeddings":false,"bos_token_id":0,"eos_token_id":1});
        if flint {
            c["mlp_only_layers"] = json!([0]);
            c["no_rope_layer_indices"] = json!([0]);
            c["num_experts"] = json!(4);
            c["num_experts_per_tok"] = json!(2);
            c["moe_intermediate_size"] = json!(32);
            c["shared_expert_intermediate_size"] = json!(64);
            c["router_score_function"] = json!("sigmoid");
            c["norm_topk_prob"] = json!(true);
        } else {
            c["embed_scale"] = json!(5.5);
            c["ffn_clamp_threshold"] = json!(20.);
            c["use_valres"] = json!(true);
            c["use_gated_attention"] = json!(true);
        }
        let mut tensors = BTreeMap::new();
        let mut add = |name: &str, shape: &[usize]| {
            tensors.insert(
                name.to_owned(),
                Tensor {
                    path: Default::default(),
                    offset: 0,
                    dtype: Dtype::F32,
                    shape: shape.to_vec(),
                },
            );
        };
        add("model.embed_tokens.weight", &[128, 32]);
        add("model.norm.weight", &[32]);
        add("lm_head.weight", &[128, 32]);
        for i in 0..2 {
            let src = format!("model.layers.{i}");
            for name in ["input_layernorm", "post_attention_layernorm"] {
                add(&format!("{src}.{name}.weight"), &[32]);
            }
            for name in ["q", "k"] {
                add(&format!("{src}.self_attn.{name}_norm.weight"), &[16]);
            }
            for (name, rows, cols) in [("q", 64, 32), ("k", 32, 32), ("v", 32, 32), ("o", 32, 64)] {
                add(
                    &format!("{src}.self_attn.{name}_proj.weight"),
                    &[rows, cols],
                );
            }
            if flint {
                add(&format!("{src}.self_attn.softmax_offset"), &[4]);
            } else {
                add(&format!("{src}.self_attn.g_proj.weight"), &[64, 32]);
                add(&format!("{src}.self_attn.value_res_lambda"), &[]);
                for name in ["pre", "post"] {
                    add(&format!("{src}.{name}_feedforward_layernorm.weight"), &[32]);
                }
            }
            let moe = flint && i == 1;
            let mut block = format!("{src}.mlp");
            let width = if moe { 64 } else { 96 };
            if moe {
                add(&format!("{block}.gate.weight"), &[4, 32]);
                for j in 0..4 {
                    for name in ["up", "gate", "down"] {
                        add(
                            &format!("{block}.experts.{j}.{name}_proj.weight"),
                            &[32, 32],
                        );
                    }
                }
                block.push_str(".shared_expert");
            }
            for (name, rows, cols) in [("gate", width, 32), ("up", width, 32), ("down", 32, width)]
            {
                add(&format!("{block}.{name}_proj.weight"), &[rows, cols]);
            }
        }
        (c, tensors)
    }

    #[test]
    fn flint_dense_prefix_and_shared_expert() {
        let (mut c, mut t) = fixture(true);
        let p = crate::model::plan(&c, &t).unwrap();
        assert!(p
            .tensors
            .iter()
            .any(|w| w.dst == "blk.1.ffn_gate_shexp.weight"));
        assert!(p.tensors.iter().any(|w| w.dst == "blk.0.attn_sinks.weight"));
        c["mlp_only_layers"] = json!([1]);
        assert!(plan(&c, &t).is_err());
        c["mlp_only_layers"] = json!([0]);
        c["no_rope_layer_indices"] = json!([2]);
        assert!(plan(&c, &t).is_err());
        c["no_rope_layer_indices"] = json!([0]);
        t.remove("model.layers.1.mlp.experts.2.gate_proj.weight");
        assert!(plan(&c, &t).is_err());
    }
    #[test]
    fn ricursive_rotates_local_layers_and_requires_complete_gates() {
        let (mut c, mut t) = fixture(false);
        let p = crate::model::plan(&c, &t).unwrap();
        assert!(
            matches!(&p.metadata["ricursive.attention.rope_pattern"],Value::Bools(v) if v==&[false,true])
        );
        assert_eq!(
            p.tensors
                .iter()
                .filter(|w| w.dst.ends_with("attn_vres_lambda.weight"))
                .count(),
            2
        );
        c["layer_types"] = json!(["full_attention", "full_attention"]);
        assert!(plan(&c, &t).is_err());
        c["layer_types"] = Json::Null;
        assert!(plan(&c, &t).is_ok());
        t.remove("model.layers.1.self_attn.g_proj.weight");
        assert!(plan(&c, &t).is_err());
    }
}
