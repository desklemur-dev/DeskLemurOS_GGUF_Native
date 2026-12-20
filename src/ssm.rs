// SPDX-License-Identifier: MIT
// Copyright (c) 2026 desklemur-dev

//! Pure Mamba checkpoints. Hybrid decoders require different per-layer layouts.
use crate::{
    model::{Plan, Transform, Weight},
    source::Tensor,
    Value,
};
use anyhow::{ensure, Context, Result};
use serde_json::Value as Json;
use std::collections::BTreeMap;

pub const MODELS: &[(&str, &str, &str)] = &[
    ("MambaForCausalLM", "mamba", "mamba"),
    ("MambaLMHeadModel", "mamba", "mamba"),
    ("FalconMambaForCausalLM", "falcon_mamba", "mamba"),
    ("Mamba2ForCausalLM", "mamba2", "mamba2"),
];

fn size(c: &Json, keys: &[&str], fallback: Option<usize>) -> Result<usize> {
    let mut found = None;
    for &key in keys {
        if !c[key].is_null() {
            let n = c[key]
                .as_u64()
                .filter(|v| (1..=1_048_576).contains(v))
                .with_context(|| format!("Invalid Mamba dimension {key}"))?
                as usize;
            ensure!(
                found.is_none() || found == Some(n),
                "Conflicting Mamba dimensions {keys:?}"
            );
            found = Some(n);
        }
    }
    found
        .or(fallback)
        .with_context(|| format!("Missing {}", keys[0]))
}

pub fn plan(c: &Json, tensors: &BTreeMap<String, Tensor>) -> Result<Plan> {
    use Transform::{Identity, NegExp, ReshapeF32};
    let &(_, kind, arch) = MODELS
        .iter()
        .find(|(_, model, _)| c["model_type"] == *model)
        .context("Invalid Mamba configuration")?;
    let v2 = arch == "mamba2";
    ensure!(
        c["use_bias"] != true
            && c["use_conv_bias"] != false
            && c["rms_norm"] != false
            && c["llm_config"].is_null()
            && c["attn_layer_idx"].as_array().is_none_or(|a| a.is_empty())
            && (c["hidden_act"].is_null()
                || matches!(c["hidden_act"].as_str(), Some("silu" | "swish"))),
        "Expected a standalone SiLU Mamba decoder with convolution bias"
    );
    let h = size(c, &["hidden_size", "d_model", "dim"], None)?;
    let layers = size(c, &["num_hidden_layers", "n_layer", "n_layers"], None)?;
    let expand = size(c, &["expand", "mamba_expand"], Some(2))?;
    ensure!(
        layers <= 512 && h <= 65_536 && expand <= 16 && (v2 || expand == 2),
        "Unsupported Mamba dimensions"
    );
    let inner = size(
        c,
        &["intermediate_size", "mamba_d_ssm", "d_inner"],
        Some(expand * h),
    )?;
    ensure!(inner == expand * h, "Inconsistent Mamba expansion");
    let kernel = size(c, &["conv_kernel", "d_conv"], Some(4))?;
    ensure!(
        (2..=1024).contains(&kernel),
        "Invalid Mamba convolution width"
    );
    let state = size(
        c,
        &["state_size", "d_state"],
        Some(if v2 { 128 } else { 16 }),
    )?;
    let mut eps = 1e-5;
    for key in ["rms_norm_eps", "layer_norm_epsilon"] {
        if !c[key].is_null() {
            eps = c[key].as_f64().with_context(|| format!("Invalid {key}"))? as f32;
        }
    }
    ensure!(
        eps.is_finite() && eps > 0.,
        "Invalid Mamba normalization epsilon"
    );

    // Mamba-1 projects a low-rank time step. Mamba-2 packs one time
    // step per head and both grouped state projections into in_proj.
    let (rank, groups, channels, packed) = if v2 {
        if !c["time_step_limit"].is_null() {
            let bounds = c["time_step_limit"]
                .as_array()
                .context("Invalid time_step_limit")?;
            ensure!(
                bounds.len() == 2
                    && bounds[0].as_f64() == Some(0.)
                    && (bounds[1].is_null() || bounds[1] == "Infinity"),
                "Mamba-2 with clipped time steps is unsupported"
            );
        }
        let width = size(c, &["head_dim", "mamba_d_head"], Some(64))?;
        let heads = size(c, &["num_heads"], Some(inner / width))?;
        let groups = size(c, &["n_groups"], Some(1))?;
        ensure!(
            inner % width == 0 && heads == inner / width && heads % groups == 0,
            "Mamba-2 heads and state groups do not divide the expanded width"
        );
        let extra = groups
            .checked_mul(2 * state)
            .filter(|&n| n <= 1_048_576)
            .context("Mamba-2 state projection too large")?;
        let channels = inner + extra;
        (heads, groups, channels, inner + channels + heads)
    } else {
        let auto = h.div_ceil(16);
        let rank = if c["time_step_rank"] == "auto" || c["dt_rank"] == "auto" {
            auto
        } else {
            size(c, &["time_step_rank", "dt_rank"], Some(auto))?
        };
        (rank, 1, inner, 2 * inner)
    };

    let prefix = if tensors
        .keys()
        .any(|name| name.starts_with("model.backbone."))
    {
        "model."
    } else {
        ""
    };
    let embeddings = ["backbone.embeddings.weight", "backbone.embedding.weight"]
        .into_iter()
        .find(|name| tensors.contains_key(&format!("{prefix}{name}")))
        .context("Missing Mamba embeddings")?;
    let vocab = tensors[&format!("{prefix}{embeddings}")]
        .shape
        .first()
        .copied()
        .context("Expected an embedding matrix")?;
    let declared = size(c, &["vocab_size"], None)?;
    let pad = size(
        c,
        &["pad_vocab_size_multiple"],
        Some(if v2 { 16 } else { 8 }),
    )?;
    ensure!(
        vocab <= 1_048_576 && (vocab == declared || vocab == declared.div_ceil(pad) * pad),
        "Unexpected Mamba vocabulary padding"
    );
    let mut metadata =
        BTreeMap::from([("general.architecture".to_owned(), Value::Str(arch.into()))]);
    for (name, n) in [
        ("vocab_size", vocab),
        ("embedding_length", h),
        ("block_count", layers),
        (
            "context_length",
            size(c, &["max_position_embeddings"], Some(1 << 20))?,
        ),
        ("feed_forward_length", 0),
        ("attention.head_count", 0),
        ("ssm.inner_size", inner),
        ("ssm.state_size", state),
        ("ssm.conv_kernel", kernel),
        ("ssm.time_step_rank", rank),
    ] {
        metadata.insert(format!("{arch}.{name}"), Value::U32(n as u32));
    }
    metadata.insert(
        format!("{arch}.attention.layer_norm_rms_epsilon"),
        Value::F32(eps),
    );
    if v2 {
        metadata.insert(format!("{arch}.ssm.group_count"), Value::U32(groups as u32));
    } else {
        metadata.insert(
            format!("{arch}.ssm.dt_b_c_rms"),
            Value::Bool(kind == "falcon_mamba"),
        );
    }
    let mut pending: BTreeMap<_, _> = tensors.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let mut weights = Vec::with_capacity(tensors.len());
    let mut add = |source: &str, target: &str, shape: &[usize], transform| -> Result<()> {
        let src = format!("{prefix}{source}");
        let t = pending
            .remove(src.as_str())
            .with_context(|| format!("Missing tensor {src}"))?;
        ensure!(
            t.shape == shape,
            "{src}: expected {shape:?}, found {:?}",
            t.shape
        );
        weights.push(Weight {
            src,
            dst: target.into(),
            permute_heads: None,
            transform,
        });
        Ok(())
    };
    add(embeddings, "token_embd.weight", &[vocab, h], Identity)?;
    add(
        "backbone.norm_f.weight",
        "output_norm.weight",
        &[h],
        Identity,
    )?;
    if tensors.contains_key(&format!("{prefix}lm_head.weight")) {
        add("lm_head.weight", "output.weight", &[vocab, h], Identity)?;
    } else {
        ensure!(
            c["tie_word_embeddings"]
                .as_bool()
                .or_else(|| c["tie_embeddings"].as_bool())
                .unwrap_or(!v2),
            "Missing untied Mamba output"
        );
    }
    for i in 0..layers {
        add(
            &format!("backbone.layers.{i}.norm.weight"),
            &format!("blk.{i}.attn_norm.weight"),
            &[h],
            Identity,
        )?;
        let mut mixer = |src: &str, dst: &str, shape: &[usize], transform| {
            add(
                &format!("backbone.layers.{i}.mixer.{src}"),
                &format!("blk.{i}.ssm_{dst}"),
                shape,
                transform,
            )
        };
        mixer("in_proj.weight", "in.weight", &[packed, h], Identity)?;
        mixer(
            "conv1d.weight",
            "conv1d.weight",
            &[channels, 1, kernel],
            ReshapeF32(vec![channels, kernel]),
        )?;
        mixer("conv1d.bias", "conv1d.bias", &[channels], Identity)?;
        mixer("out_proj.weight", "out.weight", &[h, inner], Identity)?;
        if v2 {
            mixer("dt_bias", "dt.bias", &[rank], Identity)?;
            mixer("A_log", "a", &[rank], NegExp)?;
            mixer("D", "d", &[rank], ReshapeF32(vec![rank, 1]))?;
            mixer(
                "norm.weight",
                "norm.weight",
                &[inner],
                ReshapeF32(vec![groups, inner / groups]),
            )?;
        } else {
            mixer(
                "x_proj.weight",
                "x.weight",
                &[rank + 2 * state, inner],
                Identity,
            )?;
            mixer("dt_proj.weight", "dt.weight", &[inner, rank], Identity)?;
            mixer("dt_proj.bias", "dt.bias", &[inner], Identity)?;
            mixer("A_log", "a", &[inner, state], NegExp)?;
            mixer("D", "d", &[inner], Identity)?;
        }
    }
    if let Some(key) = pending.keys().next() {
        anyhow::bail!("Unexpected Mamba checkpoint tensor {key}");
    }
    Ok(Plan {
        arch: arch.into(),
        metadata,
        tensors: weights,
        vocab,
        rope_freqs: None,
        longrope: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::source::Dtype;
    use serde_json::json;

    fn fixture(kind: &str) -> (Json, BTreeMap<String, Tensor>) {
        let mut c = json!({"model_type":kind,"hidden_size":32,"vocab_size":63,
                           "tie_word_embeddings":true,"num_hidden_layers":1,"state_size":16});
        let v2 = kind == "mamba2";
        let mut inputs = BTreeMap::new();
        let mut add = |name: &str, shape: &[usize]| {
            inputs.insert(
                format!("backbone.{name}"),
                Tensor {
                    path: Default::default(),
                    offset: 0,
                    dtype: Dtype::F32,
                    shape: shape.into(),
                },
            );
        };
        add("embeddings.weight", &[64, 32]);
        add("norm_f.weight", &[32]);
        add("layers.0.norm.weight", &[32]);
        let mut mixer = |name: &str, shape: &[usize]| add(&format!("layers.0.mixer.{name}"), shape);
        let channels = if v2 { 128 } else { 64 };
        mixer("conv1d.weight", &[channels, 1, 4]);
        mixer("conv1d.bias", &[channels]);
        mixer("out_proj.weight", &[32, 64]);
        if v2 {
            c["num_heads"] = json!(4);
            c["head_dim"] = json!(16);
            c["n_groups"] = json!(2);
            mixer("in_proj.weight", &[196, 32]);
            mixer("A_log", &[4]);
            mixer("D", &[4]);
            mixer("norm.weight", &[64]);
            mixer("dt_bias", &[4]);
        } else {
            c["time_step_rank"] = json!("auto");
            mixer("in_proj.weight", &[128, 32]);
            mixer("A_log", &[64, 16]);
            mixer("D", &[64]);
            mixer("x_proj.weight", &[34, 64]);
            mixer("dt_proj.weight", &[64, 2]);
            mixer("dt_proj.bias", &[64]);
        }
        (c, inputs)
    }

    #[test]
    fn mamba_variants_preserve_state_geometry() {
        for &(_, kind, arch) in MODELS {
            let (config, inputs) = fixture(kind);
            let p = plan(&config, &inputs).unwrap();
            assert_eq!(p.arch, arch);
            assert_eq!(p.vocab, 64);
            let op = |name: &str| &p.tensors.iter().find(|t| t.dst == name).unwrap().transform;
            assert!(matches!(op("blk.0.ssm_a"), Transform::NegExp));
            let channels = if arch == "mamba2" { 128 } else { 64 };
            assert!(
                matches!(op("blk.0.ssm_conv1d.weight"),Transform::ReshapeF32(d) if d==&[channels,4])
            );
            if arch == "mamba2" {
                assert!(
                    matches!(op("blk.0.ssm_norm.weight"),Transform::ReshapeF32(d) if d==&[2,32])
                );
                assert!(matches!(op("blk.0.ssm_d"),Transform::ReshapeF32(d) if d==&[4,1]));
            } else {
                assert!(
                    matches!(p.metadata["mamba.ssm.dt_b_c_rms"],Value::Bool(b) if b==(kind=="falcon_mamba"))
                );
            }
        }
    }

    #[test]
    fn rejects_mismatched_packing_and_hybrid_blocks() {
        let (mut config, mut inputs) = fixture("mamba2");
        config["num_heads"] = json!(5);
        assert!(plan(&config, &inputs).is_err());
        config["num_heads"] = json!(4);
        config["attn_layer_idx"] = json!([0]);
        assert!(plan(&config, &inputs).is_err());
        config["attn_layer_idx"] = json!([]);
        inputs
            .get_mut("backbone.layers.0.mixer.in_proj.weight")
            .unwrap()
            .shape[0] = 195;
        assert!(plan(&config, &inputs).is_err());
    }
}
