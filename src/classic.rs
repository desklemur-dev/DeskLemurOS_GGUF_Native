// SPDX-License-Identifier: MIT
// Copyright (c) 2026 desklemur-dev

//! GPT-family decoders with learned positions, ALiBi or rotary attention.
//! Validate the Hugging Face shapes before applying any storage transforms.
use crate::{
    model::{Plan, Transform, Weight},
    source::Tensor,
    Value,
};
use anyhow::{bail, ensure, Context, Result};
use serde_json::Value as Json;
use std::collections::BTreeMap;

pub const MODELS: &[(&str, &str, &str)] = &[
    ("GPT2LMHeadModel", "gpt2", "gpt2"),
    ("GPTNeoXForCausalLM", "gpt_neox", "gptneox"),
    ("BloomForCausalLM", "bloom", "bloom"),
    ("BloomModel", "bloom", "bloom"),
    ("GPTBigCodeForCausalLM", "gpt_bigcode", "starcoder"),
    ("Starcoder2ForCausalLM", "starcoder2", "starcoder2"),
    ("PhiForCausalLM", "phi", "phi2"),
    ("Phi3ForCausalLM", "phi3", "phi3"),
    ("FalconForCausalLM", "falcon", "falcon"),
    ("MptForCausalLM", "mpt", "mpt"),
    ("MPTForCausalLM", "mpt", "mpt"),
    ("Jais2ForCausalLM", "jais2", "jais2"),
    ("StableLmForCausalLM", "stablelm", "stablelm"),
    ("CodeShellForCausalLM", "codeshell", "codeshell"),
];

pub(crate) fn number(c: &Json, keys: &[&str], default: Option<usize>) -> Result<usize> {
    let mut value = None;
    for &key in keys {
        if !c[key].is_null() {
            let n = c[key]
                .as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .with_context(|| format!("Invalid {key}"))? as usize;
            ensure!(value.is_none() || value == Some(n), "Conflicting {keys:?}");
            value = Some(n);
        }
    }
    value
        .or(default)
        .with_context(|| format!("Missing {}", keys[0]))
}

pub(crate) fn positive(n: &Json, default: f32) -> Result<f32> {
    if n.is_null() {
        return Ok(default);
    }
    n.as_f64()
        .map(|v| v as f32)
        .filter(|v| v.is_finite() && *v > 0.)
        .context("Expected a finite positive parameter")
}

pub(crate) fn flag(c: &Json, key: &str, fallback: bool) -> Result<bool> {
    if c[key].is_null() {
        return Ok(fallback);
    }
    c[key]
        .as_bool()
        .with_context(|| format!("Invalid flag {key}"))
}

struct Dimensions {
    hidden: usize,
    intermediate: usize,
    vocab: usize,
    layers: usize,
    heads: usize,
    kv: usize,
    context: usize,
    rotary: usize,
}

impl Dimensions {
    fn read(c: &Json, arch: &str, meta: &mut BTreeMap<String, Value>) -> Result<Self> {
        let mut put = |key: &str, v| {
            meta.insert(format!("{arch}.{key}"), v);
        };
        let h = number(c, &["hidden_size", "n_embd", "d_model", "n_embed"], None)?;
        let heads = number(c, &["num_attention_heads", "n_head", "n_heads"], None)?;
        let layers = number(c, &["num_hidden_layers", "n_layer", "n_layers"], None)?;
        let vocab = number(c, &["vocab_size"], None)?;
        ensure!(
            (1..=65_536).contains(&h) && heads > 0 && h % heads == 0,
            "Invalid head dimensions"
        );
        ensure!(
            (1..=512).contains(&layers) && (1..=1_048_576).contains(&vocab),
            "Invalid layer or vocabulary size"
        );
        let dim = h / heads;
        ensure!(
            number(c, &["head_dim"], Some(dim))? == dim,
            "Nonstandard attention width"
        );
        let attn = &c["attn_config"];
        let kv = match arch {
            "starcoder" if flag(c, "multi_query", true)? => 1,
            "falcon"
                if !flag(c, "new_decoder_architecture", false)?
                    && flag(c, "multi_query", true)? =>
            {
                1
            }
            "codeshell" => number(c, &["num_query_groups"], None)?,
            "mpt" => number(attn, &["kv_n_heads"], Some(heads))?,
            _ => number(
                c,
                &["num_key_value_heads", "num_kv_heads", "n_head_kv"],
                Some(heads),
            )?,
        };
        ensure!(
            kv > 0 && heads % kv == 0,
            "Invalid number of key/value heads"
        );
        ensure!(
            kv == heads
                || matches!(
                    arch,
                    "starcoder"
                        | "starcoder2"
                        | "phi3"
                        | "mpt"
                        | "falcon"
                        | "jais2"
                        | "stablelm"
                        | "codeshell"
                ),
            "Unsupported grouped attention for {arch}"
        );
        let ratio = if arch == "mpt" {
            number(c, &["expansion_ratio"], Some(4))?
        } else {
            4
        };
        let ff = number(
            c,
            &["n_inner", "intermediate_size", "ffn_hidden_size"],
            h.checked_mul(ratio),
        )?;
        ensure!((1..=1_048_576).contains(&ff), "Invalid intermediate size");
        let default_context = match arch {
            "bloom" => Some(h),
            "falcon" => Some(2048),
            _ => None,
        };
        let mut context = number(
            c,
            &[
                "n_positions",
                "n_ctx",
                "max_position_embeddings",
                "max_seq_len",
                "seq_length",
            ],
            default_context,
        )?;
        ensure!(context > 0, "Invalid context length");

        for key in ["hidden_act", "activation_function", "hidden_activation"] {
            if !c[key].is_null() {
                let act = c[key].as_str().context("Expected an activation name")?;
                let valid = if arch == "jais2" {
                    act == "relu2"
                } else if matches!(arch, "phi3" | "stablelm") {
                    matches!(act, "silu" | "swish")
                } else {
                    matches!(act, "gelu" | "gelu_new" | "gelu_pytorch_tanh" | "gelu_fast")
                };
                ensure!(valid, "Unsupported {key} for {arch}: {act}");
            }
        }
        ensure!(
            c["add_cross_attention"] != true
                && c["scale_attn_by_inverse_layer_idx"] != true
                && c["scale_attn_weights"] != false
                && c["apply_residual_connection_post_layernorm"] != true
                && (arch == "stablelm" || c["qk_layernorm"] != true)
                && c["num_local_experts"].is_null()
                && c["num_experts"].is_null(),
            "Unsupported {arch} decoder variant"
        );
        match arch {
            "gptneox" | "stablelm" => put(
                "use_parallel_residual",
                Value::Bool(flag(c, "use_parallel_residual", arch == "gptneox")?),
            ),
            "falcon" => {
                ensure!(
                    c["alibi"] != true && c["parallel_attn"] != false && c["bias"] != true,
                    "Expected parallel Falcon with rotary attention and bias-free projections"
                );
                put("tensor_data_layout", Value::Str("jploski".into()));
            }
            "mpt" => {
                ensure!(
                    attn.is_object()
                        && attn["rope"] != true
                        && attn["qk_ln"] != true
                        && attn["softmax_scale"].is_null()
                        && c["logit_scale"].is_null(),
                    "Unsupported MPT attention or logits"
                );
                if let Some(norm) = c["norm_type"].as_str() {
                    ensure!(
                        matches!(norm, "layernorm" | "low_precision_layernorm"),
                        "Unsupported MPT norm"
                    );
                }
                let alibi = if flag(attn, "alibi", true)? {
                    positive(&attn["alibi_bias_max"], 8.)?
                } else {
                    0.
                };
                put("attention.max_alibi_bias", Value::F32(alibi));
                if !attn["clip_qkv"].is_null() {
                    put(
                        "attention.clamp_kqv",
                        Value::F32(positive(&attn["clip_qkv"], 0.)?),
                    );
                }
            }
            _ => (),
        }
        let mut rotary = 0;
        if matches!(
            arch,
            "gptneox"
                | "phi2"
                | "phi3"
                | "starcoder2"
                | "falcon"
                | "jais2"
                | "stablelm"
                | "codeshell"
        ) {
            let mut rope = &c["rope_parameters"];
            if rope.is_null() {
                rope = &c["rope_scaling"];
            } else {
                ensure!(
                    c["rope_scaling"].is_null() || c["rope_scaling"] == *rope,
                    "Conflicting rotary parameters"
                );
            }
            ensure!(
                rope.is_null() || rope.is_object(),
                "Invalid rotary parameters"
            );
            for key in ["type", "rope_type"] {
                ensure!(
                    rope[key].is_null() || rope[key] == "default" || rope[key] == "none",
                    "Unsupported {arch} rotary scaling"
                );
            }
            ensure!(
                rope["long_factor"].is_null()
                    && rope["short_factor"].is_null()
                    && rope["full_attention"].is_null()
                    && positive(&rope["factor"], 1.)? == 1.,
                "This converter requires unscaled rotary attention for {arch}"
            );
            let default_fraction = match arch {
                "gptneox" | "stablelm" => 0.25,
                "phi2" => 0.5,
                _ => 1.,
            };
            let fraction = positive(
                &rope["partial_rotary_factor"],
                positive(
                    &c["partial_rotary_factor"],
                    positive(&c["rotary_pct"], default_fraction)?,
                )?,
            )?;
            rotary = (dim as f64 * fraction as f64) as usize;
            ensure!(
                fraction <= 1. && rotary > 0 && rotary % 2 == 0,
                "Invalid rotary dimensions"
            );
            ensure!(
                matches!(arch, "phi2" | "phi3" | "gptneox" | "stablelm") || rotary == dim,
                "Partial rotary attention for {arch}"
            );
            put("rope.dimension_count", Value::U32(rotary as u32));
            let theta = positive(
                &rope["rope_theta"],
                positive(&c["rope_theta"], positive(&c["rotary_emb_base"], 10000.)?)?,
            )?;
            put("rope.freq_base", Value::F32(theta));
            let window = number(c, &["sliding_window"], Some(0))?;
            if window > 0 || arch == "phi3" {
                put("attention.sliding_window", Value::U32(window as u32));
            }
            // The pinned runtime computes full attention for these graphs. Keep
            // the published context inside the range where it is equivalent.
            if window > 0 && window < context {
                ensure!(
                    matches!(arch, "phi3" | "starcoder2"),
                    "Unexpected sliding window for {arch}"
                );
                eprintln!("Limiting {arch} context to the {window}-token attention window");
                context = window;
            }
        }
        let (eps, key) = if arch == "phi3" {
            (
                positive(&c["rms_norm_eps"], 1e-5)?,
                "attention.layer_norm_rms_epsilon",
            )
        } else {
            (
                positive(
                    &c["layer_norm_eps"],
                    positive(
                        &c["layer_norm_epsilon"],
                        positive(&c["norm_epsilon"], positive(&c["norm_eps"], 1e-5)?)?,
                    )?,
                )?,
                "attention.layer_norm_epsilon",
            )
        };
        put(key, Value::F32(eps));
        for (key, value) in [
            ("embedding_length", h),
            ("feed_forward_length", ff),
            ("attention.head_count", heads),
            ("attention.head_count_kv", kv),
            ("block_count", layers),
            ("vocab_size", vocab),
            ("context_length", context),
        ] {
            put(key, Value::U32(value as u32));
        }
        Ok(Self {
            hidden: h,
            intermediate: ff,
            vocab,
            layers,
            heads,
            kv,
            context,
            rotary,
        })
    }

    // Source rows run [group, queries..., key, value, head_dim]. GGUF stores
    // all query heads, followed by all key heads and finally all value heads.
    fn grouped_rows(&self) -> Transform {
        let dim = self.hidden / self.heads;
        let queries = self.hidden / self.kv;
        let stride = queries + 2 * dim;
        let mut rows = Vec::with_capacity(stride * self.kv);
        for (start, len) in [(0, queries), (queries, dim), (queries + dim, dim)] {
            for group in 0..self.kv {
                let first = group * stride + start;
                rows.extend(first..first + len);
            }
        }
        Transform::Rows(rows)
    }
}

pub(crate) struct Inventory<'a> {
    pub(crate) pending: BTreeMap<&'a str, &'a Tensor>,
    pub(crate) weights: Vec<Weight>,
    pub(crate) src_prefix: String,
    pub(crate) dst_prefix: String,
}

impl Inventory<'_> {
    pub(crate) fn take(&mut self, base: &str, shape: &[usize]) -> Result<String> {
        let src = format!("{}{base}", self.src_prefix);
        let tensor = self
            .pending
            .remove(src.as_str())
            .with_context(|| format!("Missing tensor {src}"))?;
        ensure!(
            tensor.shape == shape,
            "Expected {src} shape {shape:?}, found {:?}",
            tensor.shape
        );
        Ok(src)
    }

    pub(crate) fn has(&self, base: &str) -> bool {
        self.pending
            .contains_key(format!("{}{base}", self.src_prefix).as_str())
    }

    pub(crate) fn map(
        &mut self,
        base: &str,
        target: &str,
        shape: &[usize],
        transform: Transform,
    ) -> Result<()> {
        let src = self.take(base, shape)?;
        let dst = format!("{}{target}", self.dst_prefix);
        self.weights.push(Weight {
            src,
            dst,
            permute_heads: None,
            transform,
        });
        Ok(())
    }

    pub(crate) fn affine(
        &mut self,
        src: &str,
        dst: &str,
        shape: &[usize],
        bias: bool,
        transform: Transform,
    ) -> Result<()> {
        if bias {
            let (size, transform) = match &transform {
                Transform::Transpose => (shape[1], Transform::Identity),
                Transform::Rows(rows) => (shape[0], Transform::Rows(rows.clone())),
                _ => (shape[0], Transform::Identity),
            };
            self.map(
                &format!("{src}.bias"),
                &format!("{dst}.bias"),
                &[size],
                transform,
            )?;
        }
        self.map(
            &format!("{src}.weight"),
            &format!("{dst}.weight"),
            shape,
            transform,
        )
    }

    fn per_head_norm(&mut self, proj: &str, heads: usize, dim: usize) -> Result<()> {
        let src = format!("self_attn.{proj}_layernorm");
        let dst = format!("attn_{proj}_norm.weight");
        if self.has(&format!("{src}.weight")) {
            return self.map(
                &format!("{src}.weight"),
                &dst,
                &[heads, dim],
                Transform::F32,
            );
        }
        let parts = (0..heads)
            .map(|i| self.take(&format!("{src}.norms.{i}.weight"), &[dim]))
            .collect::<Result<Vec<_>>>()?;
        self.weights.push(Weight {
            src: parts[0].clone(),
            dst: format!("{}{dst}", self.dst_prefix),
            permute_heads: None,
            transform: Transform::Stack(parts),
        });
        Ok(())
    }

    fn layer(&mut self, arch: &str, d: &Dimensions, biased: bool, config: &Json) -> Result<()> {
        use Transform::{Identity, Transpose};
        let h = d.hidden;
        let ff = d.intermediate;
        let kv = h / d.heads * d.kv;
        let qkv = h + 2 * kv;
        let norm_bias = biased || matches!(arch, "falcon" | "stablelm");
        let (first, second) = match arch {
            "gpt2" | "starcoder" | "codeshell" => ("ln_1", Some("ln_2")),
            "mpt" => ("norm_1", Some("norm_2")),
            "falcon" if self.has("ln_mlp.weight") => {
                self.affine("ln_attn", "attn_norm_2", &[h], true, Identity)?;
                ("ln_mlp", None)
            }
            "stablelm" if flag(config, "use_parallel_residual", false)? => {
                ("input_layernorm", None)
            }
            "falcon" | "phi2" => ("input_layernorm", None),
            _ => ("input_layernorm", Some("post_attention_layernorm")),
        };
        self.affine(first, "attn_norm", &[h], norm_bias, Identity)?;
        if let Some(src) = second {
            self.affine(src, "ffn_norm", &[h], norm_bias, Identity)?;
        }

        // GPT-2's Conv1D uses [in, out], including the square attention projection.
        // BigCode uses [out, in] linear layers with the same source names.
        let (out, up, down) = match arch {
            "gpt2" | "starcoder" | "codeshell" => {
                if arch == "gpt2" {
                    self.affine("attn.c_attn", "attn_qkv", &[h, qkv], true, Transpose)?;
                } else {
                    self.affine("attn.c_attn", "attn_qkv", &[qkv, h], true, Identity)?;
                }
                ("attn.c_proj", "mlp.c_fc", "mlp.c_proj")
            }
            "mpt" => {
                self.affine("attn.Wqkv", "attn_qkv", &[qkv, h], biased, Identity)?;
                ("attn.out_proj", "ffn.up_proj", "ffn.down_proj")
            }
            "gptneox" | "bloom" | "falcon" => {
                let attention = if arch == "gptneox" {
                    "attention"
                } else {
                    "self_attention"
                };
                self.affine(
                    &format!("{attention}.query_key_value"),
                    "attn_qkv",
                    &[qkv, h],
                    biased,
                    d.grouped_rows(),
                )?;
                let out = if arch == "gptneox" {
                    "attention.dense"
                } else {
                    "self_attention.dense"
                };
                (out, "mlp.dense_h_to_4h", "mlp.dense_4h_to_h")
            }
            "phi3" => {
                self.affine("self_attn.qkv_proj", "attn_qkv", &[qkv, h], false, Identity)?;
                ("self_attn.o_proj", "mlp.gate_up_proj", "mlp.down_proj")
            }
            "phi2" | "starcoder2" | "jais2" | "stablelm" => {
                let projection_bias = arch != "stablelm" || flag(config, "use_qkv_bias", false)?;
                for (src, dst, rows) in [
                    ("q_proj", "attn_q", h),
                    ("k_proj", "attn_k", kv),
                    ("v_proj", "attn_v", kv),
                ] {
                    self.affine(
                        &format!("self_attn.{src}"),
                        dst,
                        &[rows, h],
                        projection_bias,
                        Identity,
                    )?;
                }
                if arch == "stablelm" {
                    if flag(config, "qk_layernorm", false)? {
                        self.per_head_norm("q", d.heads, h / d.heads)?;
                        self.per_head_norm("k", d.kv, h / d.heads)?;
                    }
                    self.affine("mlp.gate_proj", "ffn_gate", &[ff, h], false, Identity)?;
                }
                match arch {
                    "phi2" => ("self_attn.dense", "mlp.fc1", "mlp.fc2"),
                    "starcoder2" => ("self_attn.o_proj", "mlp.c_fc", "mlp.c_proj"),
                    _ => ("self_attn.o_proj", "mlp.up_proj", "mlp.down_proj"),
                }
            }
            _ => bail!("Unknown decoder {arch}"),
        };
        if arch == "gpt2" {
            self.affine(out, "attn_output", &[h, h], true, Transpose)?;
            self.affine(up, "ffn_up", &[h, ff], true, Transpose)?;
            self.affine(down, "ffn_down", &[ff, h], true, Transpose)?;
        } else {
            let up_width = if arch == "phi3" { 2 * ff } else { ff };
            self.affine(out, "attn_output", &[h, h], biased, Identity)?;
            self.affine(up, "ffn_up", &[up_width, h], biased, Identity)?;
            self.affine(down, "ffn_down", &[h, ff], biased, Identity)?;
        }
        Ok(())
    }

    fn derived(&mut self, d: &Dimensions) -> Result<()> {
        for key in ["attn", "attention", "self_attn", "self_attention"] {
            let inv = format!("{key}.rotary_emb.inv_freq");
            if d.rotary > 0 && self.has(&inv) {
                self.take(&inv, &[d.rotary / 2])?;
            }
            let mask = format!("{key}.bias");
            if self.has(&mask) {
                self.take(&mask, &[1, 1, d.context, d.context])?;
            }
            let masked = format!("{key}.masked_bias");
            if self.has(&masked) {
                self.take(&masked, &[])?;
            }
        }
        Ok(())
    }
}

pub fn plan(config: &Json, tensors: &BTreeMap<String, Tensor>) -> Result<Plan> {
    use Transform::{Identity, F32};
    let &(_, _, arch) = MODELS
        .iter()
        .find(|(_, kind, _)| config["model_type"] == *kind)
        .context("Unrecognized classic decoder")?;
    let mut metadata =
        BTreeMap::from([("general.architecture".to_owned(), Value::Str(arch.into()))]);
    let d = Dimensions::read(config, arch, &mut metadata)?;
    let mut inv = Inventory {
        pending: tensors.iter().map(|(k, v)| (k.as_str(), v)).collect(),
        weights: Vec::with_capacity(tensors.len()),
        src_prefix: String::new(),
        dst_prefix: String::new(),
    };
    let h = d.hidden;
    let biased = match arch {
        "falcon" | "phi3" | "stablelm" => false,
        "mpt" => !flag(config, "no_bias", true)?,
        _ => true,
    };
    let (prefix, embedding, norm, blocks) = match arch {
        "gptneox" => ("gpt_neox.", "embed_in", "final_layer_norm", "layers"),
        "bloom" | "falcon" => ("transformer.", "word_embeddings", "ln_f", "h"),
        "mpt" => ("transformer.", "wte", "norm_f", "blocks"),
        "gpt2" | "starcoder" | "codeshell" => ("transformer.", "wte", "ln_f", "h"),
        "phi2" => ("model.", "embed_tokens", "final_layernorm", "layers"),
        _ => ("model.", "embed_tokens", "norm", "layers"),
    };
    let prefix = if matches!(arch, "gpt2" | "bloom") && inv.has(&format!("{embedding}.weight")) {
        ""
    } else {
        prefix
    };
    let embed = format!("{prefix}{embedding}.weight");
    inv.map(&embed, "token_embd.weight", &[d.vocab, h], Identity)?;
    if arch == "bloom" {
        inv.affine(
            &format!("{prefix}word_embeddings_layernorm"),
            "token_embd_norm",
            &[h],
            true,
            Identity,
        )?;
    }
    if matches!(arch, "gpt2" | "starcoder")
        || (arch == "mpt"
            && (inv.has("transformer.wpe.weight") || config["attn_config"]["alibi"] == false))
    {
        inv.map(
            &format!("{prefix}wpe.weight"),
            "position_embd.weight",
            &[d.context, h],
            F32,
        )?;
    }
    let global_rotary = format!("{prefix}rotary_emb.inv_freq");
    if d.rotary > 0 && inv.has(&global_rotary) {
        inv.take(&global_rotary, &[d.rotary / 2])?;
    }
    inv.affine(
        &format!("{prefix}{norm}"),
        "output_norm",
        &[h],
        biased || matches!(arch, "falcon" | "stablelm"),
        Identity,
    )?;
    let head = if arch == "gptneox" {
        "embed_out"
    } else {
        "lm_head"
    };
    let tied = flag(
        config,
        "tie_word_embeddings",
        matches!(arch, "gpt2" | "starcoder" | "starcoder2" | "bloom" | "mpt"),
    )?;
    if inv.has(&format!("{head}.weight")) {
        inv.affine(head, "output", &[d.vocab, h], arch == "phi2", Identity)?;
    } else {
        ensure!(tied, "Missing untied {head}.weight");
        // These graphs require an explicit output matrix even for tied embeddings.
        if matches!(arch, "gptneox" | "phi2" | "stablelm" | "codeshell") {
            inv.weights.push(Weight {
                src: embed,
                dst: "output.weight".into(),
                permute_heads: None,
                transform: Identity,
            });
            if arch == "phi2" {
                inv.map("lm_head.bias", "output.bias", &[d.vocab], Identity)?;
            }
        }
    }
    for i in 0..d.layers {
        inv.src_prefix = format!("{prefix}{blocks}.{i}.");
        inv.dst_prefix = format!("blk.{i}.");
        inv.derived(&d)?;
        inv.layer(arch, &d, biased, config)?;
    }
    if let Some(key) = inv.pending.keys().next() {
        bail!("Unexpected {arch} tensor {key}");
    }
    Ok(Plan {
        arch: arch.into(),
        metadata,
        tensors: inv.weights,
        vocab: d.vocab,
        rope_freqs: None,
        longrope: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::source::Dtype;
    use serde_json::json;
    use std::collections::BTreeSet;

    type Inputs = BTreeMap<String, Tensor>;

    fn tensor(shape: &[usize]) -> Tensor {
        Tensor {
            path: Default::default(),
            offset: 0,
            dtype: Dtype::F32,
            shape: shape.into(),
        }
    }

    fn pair(inputs: &mut Inputs, name: &str, shape: &[usize], bias: Option<usize>) {
        inputs.insert(format!("{name}.weight"), tensor(shape));
        if let Some(n) = bias {
            inputs.insert(format!("{name}.bias"), tensor(&[n]));
        }
    }

    fn config(kind: &str) -> Json {
        json!({"model_type":kind,"hidden_size":32,"num_hidden_layers":1,"num_attention_heads":4,
            "max_position_embeddings":64,"vocab_size":65,"intermediate_size":128})
    }

    fn checked(c: &Json, inputs: &Inputs) -> Plan {
        let p = plan(c, inputs).unwrap();
        let dst: BTreeSet<_> = p.tensors.iter().map(|w| &w.dst).collect();
        assert_eq!(dst.len(), p.tensors.len());
        assert!(dst.contains(&"token_embd.weight".to_string()));
        assert!(dst.contains(&"blk.0.ffn_down.weight".to_string()));
        p
    }

    #[test]
    fn conv1d_orientation_and_linear_storage() {
        for (kind, qkv) in [("gpt2", 96), ("gpt_bigcode", 48), ("codeshell", 64)] {
            let mut c = json!({"model_type":kind,"n_layer":1,"n_head":4,"n_positions":64,
                "n_embd":32,"n_inner":null,"num_query_groups":2,"vocab_size":65});
            let mut t = Inputs::new();
            pair(&mut t, "transformer.wte", &[65, 32], None);
            if kind == "codeshell" {
                pair(&mut t, "lm_head", &[65, 32], None);
            } else {
                pair(&mut t, "transformer.wpe", &[64, 32], None);
            }
            for name in ["ln_f", "h.0.ln_1", "h.0.ln_2"] {
                pair(&mut t, &format!("transformer.{name}"), &[32], Some(32));
            }
            for (name, rows, cols) in [
                ("attn.c_attn", qkv, 32),
                ("attn.c_proj", 32, 32),
                ("mlp.c_fc", 128, 32),
                ("mlp.c_proj", 32, 128),
            ] {
                let shape = if kind == "gpt2" {
                    [cols, rows]
                } else {
                    [rows, cols]
                };
                pair(
                    &mut t,
                    &format!("transformer.h.0.{name}"),
                    &shape,
                    Some(rows),
                );
            }
            let p = checked(&c, &t);
            let n = p
                .tensors
                .iter()
                .filter(|w| matches!(w.transform, Transform::Transpose))
                .count();
            assert_eq!(n, if kind == "gpt2" { 4 } else { 0 });
            c["n_head"] = json!(0);
            assert!(plan(&c, &t).is_err());
            c["n_head"] = json!(4);
            t.get_mut("transformer.h.0.attn.c_attn.weight")
                .unwrap()
                .shape
                .reverse();
            assert!(plan(&c, &t).is_err());
        }
    }

    #[test]
    fn grouped_bias_and_weight_rows_follow_the_same_order() {
        for kind in ["bloom", "gpt_neox", "falcon"] {
            let mut c = config(kind);
            let mut t = Inputs::new();
            let (embed, norm, layer, attn) = match kind {
                "gpt_neox" => {
                    pair(&mut t, "embed_out", &[65, 32], None);
                    (
                        "gpt_neox.embed_in",
                        "gpt_neox.final_layer_norm",
                        "gpt_neox.layers.0",
                        "attention",
                    )
                }
                "bloom" => {
                    pair(&mut t, "word_embeddings_layernorm", &[32], Some(32));
                    ("word_embeddings", "ln_f", "h.0", "self_attention")
                }
                _ => {
                    c["new_decoder_architecture"] = json!(true);
                    c["num_kv_heads"] = json!(2);
                    pair(&mut t, "lm_head", &[65, 32], None);
                    (
                        "transformer.word_embeddings",
                        "transformer.ln_f",
                        "transformer.h.0",
                        "self_attention",
                    )
                }
            };
            pair(&mut t, embed, &[65, 32], None);
            pair(&mut t, norm, &[32], Some(32));
            let falcon = kind == "falcon";
            let norms = if falcon {
                ["ln_attn", "ln_mlp"]
            } else {
                ["input_layernorm", "post_attention_layernorm"]
            };
            for name in norms {
                pair(&mut t, &format!("{layer}.{name}"), &[32], Some(32));
            }
            let qkv = if falcon { 64 } else { 96 };
            for (name, rows, cols) in [
                (format!("{attn}.query_key_value"), qkv, 32),
                (format!("{attn}.dense"), 32, 32),
                ("mlp.dense_h_to_4h".into(), 128, 32),
                ("mlp.dense_4h_to_h".into(), 32, 128),
            ] {
                pair(
                    &mut t,
                    &format!("{layer}.{name}"),
                    &[rows, cols],
                    (!falcon).then_some(rows),
                );
            }
            let p = checked(&c, &t);
            let mut count = 0;
            for w in p.tensors {
                if let Transform::Rows(rows) = w.transform {
                    let heads: Vec<_> = rows.iter().step_by(8).map(|row| row / 8).collect();
                    if falcon {
                        assert_eq!(heads, [0, 1, 4, 5, 2, 6, 3, 7]);
                    } else {
                        assert_eq!(heads, [0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11]);
                    }
                    count += 1;
                }
            }
            assert_eq!(count, if falcon { 1 } else { 2 });
        }
    }

    #[test]
    fn mpt_alibi_and_clipping() {
        let c = json!({"model_type":"mpt","n_layers":1,"d_model":32,"n_heads":4,"vocab_size":65,
            "max_seq_len":64,"attn_config":{"alibi":true,"clip_qkv":2.}});
        let mut t = Inputs::new();
        pair(&mut t, "transformer.wte", &[65, 32], None);
        pair(&mut t, "transformer.norm_f", &[32], None);
        for (name, shape) in [
            ("norm_1", vec![32]),
            ("norm_2", vec![32]),
            ("attn.Wqkv", vec![96, 32]),
            ("attn.out_proj", vec![32, 32]),
            ("ffn.up_proj", vec![128, 32]),
            ("ffn.down_proj", vec![32, 128]),
        ] {
            pair(
                &mut t,
                &format!("transformer.blocks.0.{name}"),
                &shape,
                None,
            );
        }
        let p = checked(&c, &t);
        assert!(matches!(
            p.metadata["mpt.attention.clamp_kqv"],
            Value::F32(2.)
        ));
        assert!(matches!(
            p.metadata["mpt.attention.max_alibi_bias"],
            Value::F32(8.)
        ));
    }

    #[test]
    fn modern_layouts_norms_fused_weights_and_sliding_window() {
        for kind in ["phi", "phi3", "starcoder2", "stablelm", "jais2"] {
            let mut c = config(kind);
            let mut t = Inputs::new();
            let bias = !matches!(kind, "phi3" | "stablelm");
            let norm_bias = (kind != "phi3").then_some(32);
            pair(&mut t, "model.embed_tokens", &[65, 32], None);
            pair(&mut t, "lm_head", &[65, 32], (kind == "phi").then_some(65));
            let norm = if kind == "phi" {
                "model.final_layernorm"
            } else {
                "model.norm"
            };
            pair(&mut t, norm, &[32], norm_bias);
            let mut add = |name: &str, shape: &[usize], n| {
                pair(&mut t, &format!("model.layers.0.{name}"), shape, n)
            };
            add("input_layernorm", &[32], norm_bias);
            if kind != "phi" {
                add("post_attention_layernorm", &[32], norm_bias);
            }
            let (out, up, down) = match kind {
                "phi" => ("dense", "fc1", "fc2"),
                "phi3" => ("o_proj", "gate_up_proj", "down_proj"),
                "starcoder2" => ("o_proj", "c_fc", "c_proj"),
                _ => ("o_proj", "up_proj", "down_proj"),
            };
            if kind == "phi3" {
                c["sliding_window"] = json!(48);
                c["num_key_value_heads"] = json!(2);
                add("self_attn.qkv_proj", &[64, 32], None);
            } else {
                for qkv in ["q", "k", "v"] {
                    add(
                        &format!("self_attn.{qkv}_proj"),
                        &[32, 32],
                        bias.then_some(32),
                    );
                }
            }
            if kind == "stablelm" {
                c["qk_layernorm"] = json!(true);
                for side in ["q", "k"] {
                    for i in 0..4 {
                        add(&format!("self_attn.{side}_layernorm.norms.{i}"), &[8], None);
                    }
                }
                add("mlp.gate_proj", &[128, 32], None);
            }
            add(&format!("self_attn.{out}"), &[32, 32], bias.then_some(32));
            add(
                &format!("mlp.{up}"),
                &[if kind == "phi3" { 256 } else { 128 }, 32],
                bias.then_some(128),
            );
            add(&format!("mlp.{down}"), &[32, 128], bias.then_some(32));
            let p = checked(&c, &t);
            if kind == "phi3" {
                assert!(matches!(p.metadata["phi3.context_length"], Value::U32(48)));
            }
            if kind == "stablelm" {
                assert_eq!(
                    p.tensors
                        .iter()
                        .filter(|w| matches!(w.transform, Transform::Stack(_)))
                        .count(),
                    2
                );
            }
            c["rope_scaling"] = json!({"type":"longrope","long_factor":[1,1,1,1]});
            assert!(plan(&c, &t).is_err());
        }
    }
}
