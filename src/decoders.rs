// SPDX-License-Identifier: MIT
// Copyright (c) 2026 desklemur-dev

//! Dense decoder layouts with packed or grouped projections. All dimensions
//! use source order. Keep an inventory so a new layer or bias fails closed.
use crate::{
    classic::{flag, number, positive, Inventory},
    model::{rotary, Plan, Transform, Weight},
    source::{Dtype, Tensor},
    Value,
};
use anyhow::{bail, ensure, Context, Result};
use serde_json::Value as Json;
use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
};

pub const MODELS: &[(&str, &str, &str)] = &[
    ("QWenLMHeadModel", "qwen", "qwen"),
    ("BaichuanForCausalLM", "baichuan", "baichuan"),
    ("BaiChuanForCausalLM", "baichuan", "baichuan"),
    ("InternLM2ForCausalLM", "internlm2", "internlm2"),
    ("ChatGLMForConditionalGeneration", "chatglm", "chatglm"),
    ("ChatGLMModel", "chatglm", "chatglm"),
    ("GlmForCausalLM", "glm", "chatglm"),
    ("OpenELMForCausalLM", "openelm", "openelm"),
    ("JAISLMHeadModel", "jais", "jais"),
    ("GPTRefactForCausalLM", "gpt_refact", "refact"),
];

type Meta = BTreeMap<String, Value>;

#[derive(Clone, Copy)]
struct Layer {
    heads: usize,
    kv: usize,
    ff: usize,
    dim: usize,
}

impl Layer {
    // Keep a fused matrix. InternLM2 stores groups [Q..., K, V], while
    // Baichuan stores all Q, then all K, then V. Interleave the two rotary
    // halves within each Q/K head as we put the three projections in order.
    fn packed(self, grouped: bool) -> Transform {
        let width = self.dim;
        let ratio = self.heads / self.kv;
        let mut rows = Vec::with_capacity((self.heads + 2 * self.kv) * width);
        for (part, n) in [self.heads, self.kv, self.kv].into_iter().enumerate() {
            for i in 0..n {
                let head = match (part, grouped) {
                    (0, true) => i + 2 * (i / ratio),
                    (0, false) => i,
                    (_, true) => i * (ratio + 2) + ratio + part - 1,
                    (_, false) => self.heads + (part - 1) * self.kv + i,
                };
                let start = head * width;
                if part == 2 {
                    rows.extend(start..start + width);
                } else {
                    for j in 0..width / 2 {
                        rows.push(start + j);
                        rows.push(start + j + width / 2);
                    }
                }
            }
        }
        Transform::Rows(rows)
    }
}

fn openelm(c: &Json, h: usize, n: usize) -> Result<Vec<Layer>> {
    ensure!(
        flag(c, "share_input_output_layers", true)?
            && flag(c, "normalize_qk_projections", true)?
            && flag(c, "ffn_with_glu", true)?
            && (c["normalization_layer_name"].is_null()
                || c["normalization_layer_name"] == "rms_norm"),
        "Expected tied, gated, Q/K-normalized OpenELM"
    );
    let dim = number(c, &["head_dim"], None)?;
    let divisor = number(c, &["ffn_dim_divisor"], None)?;
    ensure!(
        (1..=65_536).contains(&divisor) && (2..=16384).contains(&dim) && dim.is_multiple_of(2),
        "Invalid OpenELM dimensions"
    );
    for k in ["num_query_heads", "num_kv_heads", "ffn_multipliers"] {
        ensure!(
            c[k].as_array().is_some_and(|xs| xs.len() == n),
            "Expected {n} values for {k}"
        );
    }
    (0..n)
        .map(|i| {
            let heads = c["num_query_heads"][i]
                .as_u64()
                .context("Invalid query heads")?;
            let kv = c["num_kv_heads"][i].as_u64().context("Invalid KV heads")?;
            ensure!(
                heads > 0 && heads <= 1_048_576 / dim as u64 && kv > 0 && heads.is_multiple_of(kv),
                "Invalid OpenELM heads"
            );
            let size = c["ffn_multipliers"][i]
                .as_f64()
                .context("Invalid FFN multiplier")?
                * h as f64;
            ensure!(size > 0. && size <= 1_048_576., "Invalid FFN width");
            // Round to the nearest multiple, allowing at most 10% shrinkage.
            let mut ff = (((size + divisor as f64 / 2.) as usize / divisor) * divisor).max(divisor);
            if (ff as f64) < size * 0.9 {
                ff += divisor;
            }
            Ok(Layer {
                heads: heads as usize,
                kv: kv as usize,
                dim,
                ff,
            })
        })
        .collect()
}

fn dimensions(c: &Json, arch: &str, h: usize, n: usize, meta: &mut Meta) -> Result<Vec<Layer>> {
    let layers = if arch == "openelm" {
        openelm(c, h, n)?
    } else {
        let heads = number(c, &["num_attention_heads", "n_head"], None)?;
        ensure!(
            heads > 0 && h.is_multiple_of(heads),
            "Invalid attention heads"
        );
        let dim = h / heads;
        ensure!(
            dim <= 16384
                && dim.is_multiple_of(2)
                && number(c, &["head_dim", "kv_channels", "attention_dim"], Some(dim))? == dim,
            "Invalid head width"
        );
        let kv = if arch == "refact" {
            ensure!(
                flag(c, "multi_query", true)?,
                "Refact requires multi-query attention"
            );
            1
        } else if arch == "chatglm" && c["multi_query_attention"] == false {
            heads
        } else {
            number(
                c,
                &["num_key_value_heads", "multi_query_group_num"],
                Some(heads),
            )?
        };
        ensure!(
            kv > 0
                && heads.is_multiple_of(kv)
                && (kv == heads || matches!(arch, "internlm2" | "chatglm" | "refact")),
            "Invalid KV heads for {arch}"
        );
        let ff = if arch == "refact" {
            (8 * h / 3).div_ceil(256) * 256
        } else {
            number(
                c,
                &["n_inner", "ffn_hidden_size", "intermediate_size"],
                None,
            )?
        };
        ensure!(
            (1..=1_048_576).contains(&ff) && (arch != "qwen" || ff.is_multiple_of(2)),
            "Invalid FFN width for {arch}"
        );
        vec![Layer { heads, kv, dim, ff }; n]
    };
    let mut set = |key: &str, v| {
        meta.insert(format!("{arch}.{key}"), v);
    };
    for (key, val) in [
        (
            "attention.head_count",
            layers.iter().map(|l| l.heads as u32).collect::<Vec<_>>(),
        ),
        (
            "attention.head_count_kv",
            layers.iter().map(|l| l.kv as u32).collect(),
        ),
        (
            "feed_forward_length",
            layers.iter().map(|l| l.ff as u32).collect(),
        ),
    ] {
        set(
            key,
            if arch == "openelm" {
                Value::U32s(val)
            } else {
                Value::U32(val[0])
            },
        );
    }
    set("attention.key_length", Value::U32(layers[0].dim as u32));
    set("attention.value_length", Value::U32(layers[0].dim as u32));
    Ok(layers)
}

fn rope(c: &Json, arch: &str, dim: usize, meta: &mut Meta) -> Result<Option<Vec<f32>>> {
    if matches!(arch, "refact" | "jais") {
        ensure!(
            c["rope_scaling"].is_null() && c["rope_parameters"].is_null(),
            "Unexpected rotary settings for ALiBi decoder"
        );
        return Ok(None);
    }
    let mut params = c.clone();
    let theta = match arch {
        "qwen" => {
            ensure!(
                positive(&c["rotary_pct"], 1.)? == 1.,
                "Unsupported Qwen rotary fraction"
            );
            Some(positive(&c["rotary_emb_base"], 10000.)?)
        }
        "openelm" => Some(positive(&c["rope_freq_constant"], 10000.)?),
        "chatglm" => {
            if c["partial_rotary_factor"].is_null()
                && c["rope_parameters"]["partial_rotary_factor"].is_null()
                && c["rope_scaling"]["partial_rotary_factor"].is_null()
            {
                params["partial_rotary_factor"] = Json::from(0.5);
            }
            if c["rope_ratio"].is_null() {
                None
            } else {
                Some(10000. * positive(&c["rope_ratio"], 1.)?)
            }
        }
        _ => None,
    };
    if let Some(base) = theta {
        ensure!(
            base.is_finite() && positive(&c["rope_theta"], base)? == base,
            "Conflicting rotary frequencies"
        );
        params["rope_theta"] = Json::from(base);
    }
    meta.insert(
        format!("{arch}.rope.dimension_count"),
        Value::U32(dim as u32),
    );
    rotary(&params, arch, dim as u32, meta)
}

fn split(inv: &mut Inventory, src: &str, dst: [&str; 2], rows: usize, cols: usize) -> Result<()> {
    let src = inv.take(&format!("{src}.weight"), &[2 * rows, cols])?;
    for (i, name) in dst.iter().enumerate() {
        inv.weights.push(Weight {
            src: src.clone(),
            dst: format!("{}{name}.weight", inv.dst_prefix),
            permute_heads: None,
            transform: Transform::SliceRows(i * rows, rows),
        });
    }
    Ok(())
}

// JAIS stores the slopes as a buffer. The first slope encodes the maximum
// ALiBi bias for the largest power-of-two subset of the attention heads.
fn jais_alibi(t: &Tensor, heads: usize) -> Result<f32> {
    ensure!(
        t.shape.iter().product::<usize>() == heads,
        "Invalid JAIS slope shape"
    );
    let mut f = File::open(&t.path)?;
    f.seek(SeekFrom::Start(t.offset))?;
    let mut buf = [0; 4];
    f.read_exact(&mut buf[..t.dtype.size()])?;
    let slope = match t.dtype {
        Dtype::F32 => f32::from_le_bytes(buf),
        Dtype::F16 => half::f16::from_le_bytes([buf[0], buf[1]]).to_f32(),
        Dtype::BF16 => half::bf16::from_le_bytes([buf[0], buf[1]]).to_f32(),
    };
    let bias = -(slope.log2() * (1u32 << heads.ilog2()) as f32).round();
    ensure!(bias.is_finite() && bias > 0., "Invalid JAIS ALiBi slope");
    Ok(bias)
}

fn jais_scales(c: &Json) -> Result<(Transform, Transform)> {
    ensure!(
        c["activation_function"] == "swiglu" && c["position_embedding_type"] == "alibi",
        "Expected JAIS SwiGLU with ALiBi"
    );
    let require = |key: &str| -> Result<f32> {
        ensure!(!c[key].is_null(), "Missing {key}");
        positive(&c[key], 1.)
    };
    let embedding = require(if c["mup_embeddings_scale"].is_null() {
        "embeddings_scale"
    } else {
        "mup_embeddings_scale"
    })?;
    let output = if c["mup_output_alpha"].is_null() {
        require("width_scale")?
    } else {
        require("mup_output_alpha")? * require("mup_width_scale")?
    };
    ensure!(
        output > 0. && output.is_finite(),
        "Invalid JAIS output scale"
    );
    Ok((Transform::Scale(embedding), Transform::Scale(output)))
}

fn block(inv: &mut Inventory, kind: &str, c: &Json, h: usize, layer: Layer) -> Result<()> {
    use Transform::{Identity, Transpose};
    let Layer {
        heads,
        kv,
        dim,
        mut ff,
    } = layer;
    let q = dim * heads;
    let k = dim * kv;
    let qkv = q + 2 * k;
    let (first, second) = match kind {
        "baichuan" | "chatglm" | "glm" => ("input_layernorm", "post_attention_layernorm"),
        "internlm2" => ("attention_norm", "ffn_norm"),
        "openelm" => ("attn_norm", "ffn_norm"),
        _ => ("ln_1", "ln_2"),
    };
    inv.affine(first, "attn_norm", &[h], kind == "jais", Identity)?;
    inv.affine(second, "ffn_norm", &[h], kind == "jais", Identity)?;

    let (out, gate, up, down) = match kind {
        "qwen" => {
            inv.affine("attn.c_attn", "attn_qkv", &[qkv, h], true, Identity)?;
            ff /= 2;
            ("attn.c_proj", "mlp.w2", "mlp.w1", "mlp.c_proj")
        }
        "baichuan" => {
            inv.affine(
                "self_attn.W_pack",
                "attn_qkv",
                &[qkv, h],
                false,
                layer.packed(false),
            )?;
            (
                "self_attn.o_proj",
                "mlp.gate_proj",
                "mlp.up_proj",
                "mlp.down_proj",
            )
        }
        "internlm2" => {
            inv.affine(
                "attention.wqkv",
                "attn_qkv",
                &[qkv, h],
                false,
                layer.packed(true),
            )?;
            (
                "attention.wo",
                "feed_forward.w1",
                "feed_forward.w3",
                "feed_forward.w2",
            )
        }
        "chatglm" => {
            inv.affine(
                "self_attention.query_key_value",
                "attn_qkv",
                &[qkv, h],
                flag(c, "add_qkv_bias", true)?,
                Identity,
            )?;
            (
                "self_attention.dense",
                "",
                "mlp.dense_h_to_4h",
                "mlp.dense_4h_to_h",
            )
        }
        "glm" => {
            let bias = flag(c, "attention_bias", true)?;
            for (side, width) in [("q", q), ("k", k), ("v", k)] {
                inv.affine(
                    &format!("self_attn.{side}_proj"),
                    &format!("attn_{side}"),
                    &[width, h],
                    bias,
                    Identity,
                )?;
            }
            ("self_attn.o_proj", "", "mlp.gate_up_proj", "mlp.down_proj")
        }
        "openelm" => {
            inv.affine("attn.qkv_proj", "attn_qkv", &[qkv, h], false, Identity)?;
            inv.affine("attn.q_norm", "attn_q_norm", &[dim], false, Identity)?;
            inv.affine("attn.k_norm", "attn_k_norm", &[dim], false, Identity)?;
            split(inv, "ffn.proj_1", ["ffn_gate", "ffn_up"], ff, h)?;
            ("attn.out_proj", "", "", "ffn.proj_2")
        }
        "gpt_refact" => {
            inv.affine("attn.q", "attn_q", &[q, h], false, Identity)?;
            split(inv, "attn.kv", ["attn_k", "attn_v"], k, h)?;
            if inv.has("mlp.gate_up_proj.weight") {
                split(inv, "mlp.gate_up_proj", ["ffn_gate", "ffn_up"], ff, h)?;
                ("attn.c_proj", "", "", "mlp.c_proj")
            } else {
                ("attn.c_proj", "mlp.linear_1", "mlp.linear_3", "mlp.c_proj")
            }
        }
        "jais" => {
            for (base, target, shape) in [
                ("attn.c_attn", "attn_qkv", [h, qkv]),
                ("attn.c_proj", "attn_output", [q, h]),
                ("mlp.c_fc", "ffn_up", [h, ff]),
                ("mlp.c_fc2", "ffn_gate", [h, ff]),
                ("mlp.c_proj", "ffn_down", [ff, h]),
            ] {
                inv.affine(base, target, &shape, true, Transpose)?;
            }
            return Ok(());
        }
        _ => bail!("Unknown decoder {kind}"),
    };
    inv.affine(out, "attn_output", &[h, q], false, Identity)?;
    if !gate.is_empty() {
        inv.affine(gate, "ffn_gate", &[ff, h], false, Identity)?;
    }
    if !up.is_empty() {
        let rows = if matches!(kind, "glm" | "chatglm") {
            ff * 2
        } else {
            ff
        };
        inv.affine(up, "ffn_up", &[rows, h], false, Identity)?;
    }
    inv.affine(down, "ffn_down", &[h, ff], false, Identity)
}

fn context(c: &Json, arch: &str) -> Result<usize> {
    let mut ctx = number(
        c,
        &[
            "max_position_embeddings",
            "n_positions",
            "max_context_length",
            "model_max_length",
        ],
        if c["seq_length"].is_null() {
            None
        } else {
            Some(number(c, &["seq_length"], None)?)
        },
    )?;
    if !c["seq_length"].is_null() {
        let seq = number(c, &["seq_length"], None)?;
        ensure!(ctx == seq || arch == "qwen", "Conflicting context length");
        // The static Qwen graph does not apply dynamic NTK / log-n scaling
        // beyond the training sequence length.
        if arch == "qwen" && (flag(c, "use_dynamic_ntk", true)? || flag(c, "use_logn_attn", true)?)
        {
            ctx = ctx.min(seq);
        }
    }
    ensure!(ctx > 0 && ctx <= i32::MAX as usize, "Invalid context");
    Ok(ctx)
}

pub fn plan(c: &Json, tensors: &BTreeMap<String, Tensor>) -> Result<Plan> {
    use Transform::Identity;
    let &(_, kind, arch) = MODELS
        .iter()
        .find(|(_, kind, _)| c["model_type"] == *kind)
        .context("Unsupported decoder")?;
    let h = number(c, &["hidden_size", "n_embd", "model_dim"], None)?;
    let n = number(
        c,
        &[
            "num_layers",
            "num_hidden_layers",
            "num_transformer_layers",
            "n_layer",
        ],
        None,
    )?;
    let vocab = if !c["padded_vocab_size"].is_null() && kind == "chatglm" {
        let padded = number(c, &["padded_vocab_size"], None)?;
        ensure!(
            number(c, &["vocab_size"], Some(padded))? <= padded,
            "Invalid padded vocabulary"
        );
        padded
    } else {
        number(c, &["vocab_size"], None)?
    };
    ensure!(
        (1..=65_536).contains(&h) && (1..=512).contains(&n) && (1..=1_048_576).contains(&vocab),
        "Invalid model dimensions"
    );
    ensure!(
        arch != "baichuan" || matches!(n, 32 | 40),
        "Baichuan runtime recognizes only 32-layer rotary or 40-layer ALiBi"
    );
    ensure!(
        c["sliding_window"].is_null()
            && c["num_experts"].is_null()
            && c["num_local_experts"].is_null()
            && c["add_cross_attention"] != true
            && c["apply_residual_connection_post_layernorm"] != true
            && c["add_bias_linear"] != true
            && c["rmsnorm"] != false
            && c["post_layer_norm"] != false
            && c["original_rope"] != false,
        "Unsupported {arch} variant"
    );
    if arch != "jais" {
        for key in ["activation_function", "activation_fn_name", "hidden_act"] {
            ensure!(
                c[key].is_null() || matches!(c[key].as_str(), Some("silu" | "swish" | "swiglu")),
                "Unsupported {arch} activation"
            );
        }
    }
    let ctx = context(c, arch)?;
    let mut meta = Meta::from([("general.architecture".into(), Value::Str(arch.into()))]);
    for (key, v) in [
        ("block_count", n),
        ("embedding_length", h),
        ("context_length", ctx),
        ("vocab_size", vocab),
    ] {
        meta.insert(format!("{arch}.{key}"), Value::U32(v as u32));
    }
    let layers = dimensions(c, arch, h, n, &mut meta)?;
    let eps_key = if arch == "jais" {
        "layer_norm_epsilon"
    } else {
        "layer_norm_rms_epsilon"
    };
    let mut eps = if matches!(arch, "openelm" | "qwen" | "baichuan") {
        1e-6
    } else {
        1e-5
    };
    for key in ["layer_norm_epsilon", "layernorm_epsilon", "rms_norm_eps"] {
        eps = positive(&c[key], eps)?;
    }
    meta.insert(format!("{arch}.attention.{eps_key}"), Value::F32(eps));
    let freqs = rope(c, arch, layers[0].dim, &mut meta)?;
    let rot = match meta.get(&format!("{arch}.rope.dimension_count")) {
        Some(Value::U32(n)) => *n as usize,
        _ => 0,
    };
    let mut inv = Inventory {
        pending: tensors.iter().map(|(k, t)| (k.as_str(), t)).collect(),
        weights: Vec::with_capacity(tensors.len()),
        src_prefix: String::new(),
        dst_prefix: String::new(),
    };
    let (embed, norm, head, blocks) = match kind {
        "chatglm" => (
            "transformer.embedding.word_embeddings",
            "transformer.encoder.final_layernorm",
            "transformer.output_layer",
            "transformer.encoder.layers",
        ),
        "glm" | "baichuan" => (
            "model.embed_tokens",
            "model.norm",
            "lm_head",
            "model.layers",
        ),
        "internlm2" => (
            "model.tok_embeddings",
            "model.norm",
            "output",
            "model.layers",
        ),
        "openelm" => (
            "transformer.token_embeddings",
            "transformer.norm",
            "",
            "transformer.layers",
        ),
        _ => (
            "transformer.wte",
            "transformer.ln_f",
            "lm_head",
            "transformer.h",
        ),
    };
    let (embedding, output) = if arch == "jais" {
        let mut bias = None;
        for (name, tensor) in tensors
            .iter()
            .filter(|(name, _)| name.ends_with(".relative_pe.slopes"))
        {
            let value = jais_alibi(tensor, layers[0].heads)?;
            ensure!(
                bias.is_none() || bias == Some(value),
                "Conflicting JAIS ALiBi slopes"
            );
            bias = Some(value);
            inv.pending.remove(name.as_str());
        }
        meta.insert(
            "jais.attention.max_alibi_bias".into(),
            Value::F32(bias.unwrap_or(8.)),
        );
        jais_scales(c)?
    } else {
        (Identity, Identity)
    };
    let embed = format!("{embed}.weight");
    inv.map(&embed, "token_embd.weight", &[vocab, h], embedding)?;
    inv.affine(norm, "output_norm", &[h], arch == "jais", Identity)?;
    if !head.is_empty() {
        let head = format!("{head}.weight");
        if inv.has(&head) {
            inv.map(&head, "output.weight", &[vocab, h], output)?;
        } else {
            ensure!(
                flag(c, "tie_word_embeddings", false)?,
                "Missing untied {head}"
            );
            if matches!(arch, "jais" | "baichuan" | "internlm2" | "qwen") {
                inv.weights.push(Weight {
                    src: embed,
                    dst: "output.weight".to_owned(),
                    permute_heads: None,
                    transform: output,
                });
            }
        }
    }
    for key in [
        "transformer.rotary_pos_emb.inv_freq",
        "transformer.rotary_emb.inv_freq",
        "model.rotary_emb.inv_freq",
    ] {
        if rot > 0 && inv.has(key) {
            inv.take(key, &[rot / 2])?;
        }
    }
    for (i, l) in layers.into_iter().enumerate() {
        inv.src_prefix = format!("{blocks}.{i}.");
        inv.dst_prefix = format!("blk.{i}.");
        for key in [
            "self_attn.rotary_emb.inv_freq",
            "attention.rotary_emb.inv_freq",
            "attn.pos_embedding.inv_freq",
        ] {
            if rot > 0 && inv.has(key) {
                inv.take(key, &[rot / 2])?;
            }
        }
        if arch == "jais" && inv.has("attn.bias") {
            inv.take("attn.bias", &[1, 1, ctx, ctx])?;
        }
        block(&mut inv, kind, c, h, l)?;
    }
    if let Some(key) = inv.pending.keys().next() {
        bail!("Unexpected {arch} tensor {key}");
    }
    Ok(Plan {
        arch: arch.into(),
        metadata: meta,
        tensors: inv.weights,
        vocab,
        rope_freqs: freqs,
        longrope: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::collections::BTreeSet;

    #[test]
    fn packed_rotary_pairs_and_group_order() {
        let layer = Layer {
            heads: 4,
            kv: 2,
            dim: 4,
            ff: 64,
        };
        let Transform::Rows(order) = layer.packed(true) else {
            panic!()
        };
        assert_eq!(
            order,
            [
                0, 2, 1, 3, 4, 6, 5, 7, 16, 18, 17, 19, 20, 22, 21, 23, // Q
                8, 10, 9, 11, 24, 26, 25, 27, // K
                12, 13, 14, 15, 28, 29, 30, 31, // V
            ]
        );
        let Transform::Rows(order) = (Layer { heads: 2, ..layer }).packed(false) else {
            panic!()
        };
        assert_eq!(
            order,
            [
                0, 2, 1, 3, 4, 6, 5, 7, 8, 10, 9, 11, 12, 14, 13, 15, 16, 17, 18, 19, 20, 21, 22,
                23
            ]
        );
    }

    #[test]
    fn context_and_rotary_variants() {
        let qwen =
            json!({"max_position_embeddings":32768,"seq_length":8192,"use_dynamic_ntk":true});
        assert_eq!(context(&qwen, "qwen").unwrap(), 8192);
        assert!(context(&qwen, "internlm2").is_err());
        let mut meta = Meta::new();
        rope(&json!({"rope_ratio":4}), "chatglm", 128, &mut meta).unwrap();
        assert!(matches!(
            meta["chatglm.rope.dimension_count"],
            Value::U32(64)
        ));
        assert!(matches!(meta["chatglm.rope.freq_base"], Value::F32(40000.)));
        let rope_cfg = json!({"rope_scaling":{"rope_type":"llama3","factor":8.,"low_freq_factor":1.,"high_freq_factor":4.,"original_max_position_embeddings":8192}});
        let freq = rope(&rope_cfg, "llama", 80, &mut meta).unwrap().unwrap();
        assert_eq!(freq.len(), 40);
        assert!(rope(&rope_cfg, "internlm2", 80, &mut meta).is_err());
    }

    #[test]
    fn openelm_layer_widths_and_projection_splits() {
        let mut cfg = json!({"num_query_heads":[2,4],"num_kv_heads":[1,2],"head_dim":8,
            "ffn_dim_divisor":16, "ffn_multipliers":[0.66,2.5]});
        let mut meta = Meta::new();
        let layers = dimensions(&cfg, "openelm", 32, 2, &mut meta).unwrap();
        assert_eq!(layers[0].ff, 32);
        assert!(matches!(&meta["openelm.feed_forward_length"],Value::U32s(v) if v==&[32,80]));
        cfg["num_kv_heads"][0] = json!(3);
        assert!(openelm(&cfg, 32, 2).is_err());
        cfg["num_kv_heads"] = json!([1]);
        assert!(openelm(&cfg, 32, 2).is_err());
    }

    #[test]
    fn jais_projection_scales_are_distinct() {
        let mut cfg = json!({"activation_function":"swiglu","position_embedding_type":"alibi",
            "mup_embeddings_scale":2.0,"mup_output_alpha":1.5,"mup_width_scale":0.25});
        assert!(matches!(
            jais_scales(&cfg).unwrap(),
            (Transform::Scale(2.), Transform::Scale(0.375))
        ));
        cfg["mup_width_scale"] = Json::Null;
        assert!(jais_scales(&cfg).is_err());
    }

    fn weight(shape: &[usize]) -> Tensor {
        Tensor {
            path: Default::default(),
            offset: 0,
            dtype: Dtype::F32,
            shape: shape.to_vec(),
        }
    }

    #[test]
    fn packed_decoder_inventories_are_checked_before_writing() {
        for kind in [
            "qwen",
            "jais",
            "gpt_refact",
            "openelm",
            "glm",
            "chatglm",
            "baichuan",
            "internlm2",
        ] {
            let jais = kind == "jais";
            let n = if kind == "baichuan" { 32 } else { 1 };
            let mut cfg = json!({"model_type":kind,"num_hidden_layers":n,"hidden_size":32,
                "num_attention_heads":4,"max_position_embeddings":128,"vocab_size":65,"intermediate_size":64});
            let (embed, norm, head, prefix, first, second) = match kind {
                "openelm" => {
                    cfg = json!({"model_type":kind,"vocab_size":65,"model_dim":32,"num_transformer_layers":1,
                        "num_query_heads":[2],"num_kv_heads":[1],"head_dim":8,"max_context_length":128,
                        "ffn_multipliers":[1.5],"ffn_dim_divisor":16});
                    (
                        "transformer.token_embeddings",
                        "transformer.norm",
                        "",
                        "transformer.layers",
                        "attn_norm",
                        "ffn_norm",
                    )
                }
                "internlm2" => {
                    cfg["num_key_value_heads"] = json!(2);
                    (
                        "model.tok_embeddings",
                        "model.norm",
                        "output",
                        "model.layers",
                        "attention_norm",
                        "ffn_norm",
                    )
                }
                "glm" | "baichuan" => (
                    "model.embed_tokens",
                    "model.norm",
                    "lm_head",
                    "model.layers",
                    "input_layernorm",
                    "post_attention_layernorm",
                ),
                "chatglm" => {
                    cfg["multi_query_group_num"] = json!(2);
                    cfg["padded_vocab_size"] = json!(65);
                    cfg["vocab_size"] = Json::Null;
                    (
                        "transformer.embedding.word_embeddings",
                        "transformer.encoder.final_layernorm",
                        "transformer.output_layer",
                        "transformer.encoder.layers",
                        "input_layernorm",
                        "post_attention_layernorm",
                    )
                }
                _ => (
                    "transformer.wte",
                    "transformer.ln_f",
                    "lm_head",
                    "transformer.h",
                    "ln_1",
                    "ln_2",
                ),
            };
            let mut inputs = BTreeMap::new();
            inputs.insert(format!("{embed}.weight"), weight(&[65, 32]));
            if !head.is_empty() {
                inputs.insert(format!("{head}.weight"), weight(&[65, 32]));
            }
            inputs.insert(format!("{norm}.weight"), weight(&[32]));
            if jais {
                cfg["position_embedding_type"] = json!("alibi");
                cfg["activation_function"] = json!("swiglu");
                cfg["embeddings_scale"] = json!(1.);
                cfg["width_scale"] = json!(1.);
                inputs.insert(format!("{norm}.bias"), weight(&[32]));
            }
            let matrices: &[(&str, usize, usize)] = match kind {
                "qwen" => &[
                    ("attn.c_attn", 96, 32),
                    ("attn.c_proj", 32, 32),
                    ("mlp.w1", 32, 32),
                    ("mlp.w2", 32, 32),
                    ("mlp.c_proj", 32, 32),
                ],
                "jais" => &[
                    ("attn.c_attn", 32, 96),
                    ("attn.c_proj", 32, 32),
                    ("mlp.c_fc", 32, 64),
                    ("mlp.c_fc2", 32, 64),
                    ("mlp.c_proj", 64, 32),
                ],
                "gpt_refact" => &[
                    ("attn.q", 32, 32),
                    ("attn.kv", 16, 32),
                    ("attn.c_proj", 32, 32),
                    ("mlp.gate_up_proj", 512, 32),
                    ("mlp.c_proj", 32, 256),
                ],
                "openelm" => &[
                    ("attn.qkv_proj", 32, 32),
                    ("attn.out_proj", 32, 16),
                    ("ffn.proj_1", 96, 32),
                    ("ffn.proj_2", 32, 48),
                ],
                "glm" => &[
                    ("self_attn.q_proj", 32, 32),
                    ("self_attn.k_proj", 32, 32),
                    ("self_attn.v_proj", 32, 32),
                    ("self_attn.o_proj", 32, 32),
                    ("mlp.gate_up_proj", 128, 32),
                    ("mlp.down_proj", 32, 64),
                ],
                "chatglm" => &[
                    ("self_attention.query_key_value", 64, 32),
                    ("self_attention.dense", 32, 32),
                    ("mlp.dense_h_to_4h", 128, 32),
                    ("mlp.dense_4h_to_h", 32, 64),
                ],
                "baichuan" => &[
                    ("self_attn.W_pack", 96, 32),
                    ("self_attn.o_proj", 32, 32),
                    ("mlp.gate_proj", 64, 32),
                    ("mlp.up_proj", 64, 32),
                    ("mlp.down_proj", 32, 64),
                ],
                "internlm2" => &[
                    ("attention.wqkv", 64, 32),
                    ("attention.wo", 32, 32),
                    ("feed_forward.w1", 64, 32),
                    ("feed_forward.w3", 64, 32),
                    ("feed_forward.w2", 32, 64),
                ],
                _ => unreachable!("missing test layout for {kind}"),
            };
            for i in 0..n {
                for name in [first, second] {
                    inputs.insert(format!("{prefix}.{i}.{name}.weight"), weight(&[32]));
                    if jais {
                        inputs.insert(format!("{prefix}.{i}.{name}.bias"), weight(&[32]));
                    }
                }
                if kind == "openelm" {
                    for name in ["attn.q_norm", "attn.k_norm"] {
                        inputs.insert(format!("{prefix}.{i}.{name}.weight"), weight(&[8]));
                    }
                }
                for &(name, r, s) in matrices {
                    inputs.insert(format!("{prefix}.{i}.{name}.weight"), weight(&[r, s]));
                    if jais
                        || name == "attn.c_attn"
                        || name == "self_attention.query_key_value"
                        || kind == "glm"
                            && matches!(
                                name,
                                "self_attn.q_proj" | "self_attn.k_proj" | "self_attn.v_proj"
                            )
                    {
                        inputs.insert(
                            format!("{prefix}.{i}.{name}.bias"),
                            weight(&[if jais { s } else { r }]),
                        );
                    }
                }
            }
            let p = plan(&cfg, &inputs).unwrap();
            let names: BTreeSet<_> = p.tensors.iter().map(|w| w.dst.as_str()).collect();
            assert_eq!(names.len(), p.tensors.len());
            assert!(names.contains("blk.0.ffn_down.weight"));
            if matches!(kind, "gpt_refact" | "openelm") {
                let w = p
                    .tensors
                    .iter()
                    .find(|w| w.dst == "blk.0.ffn_up.weight")
                    .unwrap();
                assert!(matches!(w.transform,Transform::SliceRows(s,len) if s==len && len>0));
            }
            inputs.insert(
                format!("{prefix}.0.{}.weight", matrices[0].0),
                weight(&[17, 31]),
            );
            assert!(plan(&cfg, &inputs).is_err());
        }
    }
}
