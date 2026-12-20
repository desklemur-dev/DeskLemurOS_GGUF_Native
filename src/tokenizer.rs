// SPDX-License-Identifier: MIT
// Copyright (c) 2026 desklemur-dev

//! Preserve HF token IDs, including added special tokens and padded embedding rows.
//! Only data files are consumed. No tokenizer code or remote extensions run here.
use crate::{json, model::Plan, read_bytes, sentencepiece, Value};
use anyhow::{bail, ensure, Context, Result};
use serde_json::Value as Json;
use std::{collections::HashSet, path::Path};

const BIG: u64 = 64 << 20;
const SMALL: u64 = 8 << 20;
const NORMAL: i32 = 1;
const UNKNOWN: i32 = 2;
const CONTROL: i32 = 3;
const USER: i32 = 4;
const UNUSED: i32 = 5;
const BYTE: i32 = 6;

struct Vocab {
    tokens: Vec<String>,
    types: Vec<i32>,
    scores: Vec<f32>,
}

impl Vocab {
    fn new(n: usize) -> Result<Self> {
        ensure!((1..=1_048_576).contains(&n), "Unsupported vocabulary size");
        Ok(Self {
            tokens: vec![String::new(); n],
            types: vec![UNUSED; n],
            scores: vec![-1000.; n],
        })
    }

    fn put(&mut self, id: usize, text: &str, kind: i32, score: f32) -> Result<()> {
        let token = self
            .tokens
            .get_mut(id)
            .context("Token ID exceeds embedding rows")?;
        ensure!(
            !text.is_empty() && text.len() <= 65536,
            "Invalid token length"
        );
        ensure!(
            token.is_empty() || token.as_str() == text,
            "Conflicting token at ID {id}"
        );
        if token.is_empty() {
            token.push_str(text);
            self.scores[id] = score;
            self.types[id] = kind;
        } else if !matches!(self.types[id], BYTE | UNKNOWN | CONTROL) {
            self.types[id] = kind;
        }
        Ok(())
    }

    fn added(&mut self, id: usize, obj: &Json) -> Result<()> {
        let text = content(obj).context("Invalid added token")?;
        let kind = if obj["special"].as_bool().unwrap_or(false) {
            CONTROL
        } else {
            USER
        };
        self.put(id, text, kind, -1000.)
    }

    fn finish(&mut self) -> Result<()> {
        ensure!(self.types.contains(&NORMAL), "No normal vocabulary tokens");
        let mut seen = HashSet::new();
        for (id, text) in self.tokens.iter_mut().enumerate() {
            if text.is_empty() {
                *text = format!("[PAD{id}]");
            }
            ensure!(
                seen.insert(text.as_str()),
                "Duplicate token text at ID {id}"
            );
        }
        Ok(())
    }
}

fn content(x: &Json) -> Option<&str> {
    x.as_str().or_else(|| x["content"].as_str())
}

fn optional(dir: &Path, name: &str) -> Result<Json> {
    let path = dir.join(name);
    if path.try_exists()? {
        json(&path, SMALL)
    } else {
        Ok(Json::Null)
    }
}

fn index(x: &Json) -> Result<usize> {
    Ok(usize::try_from(x.as_u64().context("Invalid token ID")?)?)
}

fn merge(x: &Json) -> Result<String> {
    if let Some(s) = x.as_str() {
        ensure!(s.contains(' '), "Malformed BPE merge");
        return Ok(s.to_owned());
    }
    let pair = x.as_array().context("Expected BPE pair")?;
    ensure!(pair.len() == 2, "Expected two BPE pieces");
    let a = pair[0].as_str().context("Invalid first BPE piece")?;
    let b = pair[1].as_str().context("Invalid second BPE piece")?;
    Ok(format!("{a} {b}"))
}

fn pretokenizer(tokenizer: &Json, arch: &str) -> Result<&'static str> {
    let pre = &tokenizer["pre_tokenizer"];
    let steps = pre["pretokenizers"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_else(|| std::slice::from_ref(pre));
    // Multiple sequential splits have meaning together. Looking only at
    // the final regex loses the distinction between LLM and Coder.
    if matches!(arch, "deepseek" | "deepseek2") {
        if let [splits @ .., digits, byte] = steps {
            if matches!(splits.len(), 4 | 5)
                && digits["type"] == "Digits"
                && digits["individual_digits"] == true
                && byte["type"] == "ByteLevel"
                && byte["use_regex"] == false
                && splits.iter().all(|s| {
                    s["type"] == "Split"
                        && s["pattern"]["Regex"].is_string()
                        && s["behavior"] == "Isolated"
                        && s["invert"] != true
                })
                && splits[0]["pattern"]["Regex"] == "[\r\n]"
            {
                if splits.len() == 5 && splits[3]["pattern"]["Regex"] == r"\s+$" {
                    return Ok("deepseek-llm");
                }
                if splits.len() == 4
                    && splits[1]["pattern"]["Regex"] == r"\s?\p{L}+"
                    && splits[2]["pattern"]["Regex"] == r"\s?\p{P}+"
                {
                    return Ok("deepseek-coder");
                }
            }
        }
    }
    if arch == "falcon" {
        if let [punct, byte, digits, split] = steps {
            if punct["type"] == "Punctuation"
                && punct["behavior"] == "Contiguous"
                && byte["type"] == "ByteLevel"
                && byte["use_regex"] == true
                && digits["type"] == "Digits"
                && digits["individual_digits"] == false
                && split["type"] == "Split"
                && split["pattern"]["Regex"] == "[0-9][0-9][0-9]"
                && split["behavior"] == "Isolated"
            {
                return Ok("falcon");
            }
        }
    }
    // Use the tokenizer's split rule where present. Qwen splits numbers into
    // single digits and Llama 3 groups them in runs of up to three.
    let mut byte_level = false;
    let mut digits = false;
    let mut pattern = None;
    for step in steps {
        match step["type"].as_str() {
            Some("ByteLevel") => byte_level = true,
            Some("Digits") if step["individual_digits"] == true => digits = true,
            Some("Split") => {
                pattern = Some(
                    step["pattern"]["Regex"]
                        .as_str()
                        .context("Unsupported BPE split")?,
                )
            }
            None if pre.is_null() => (),
            _ => bail!("Unsupported tokenizer pre-processing"),
        }
    }
    // The GGUF loader has family-specific rules for these byte-level
    // tokenizers. A bare ByteLevel with no split rule keeps GPT-2 semantics.
    if byte_level && (pattern.is_some() || digits) {
        match arch {
            "flint" => return Ok("flint"),
            "domynedge" => return Ok("domyn-edge"),
            "bienenelfe1" => return Ok("qwen2"),
            "falcon" => return Ok("falcon"),
            "bloom" => return Ok("bloom"),
            "starcoder" | "starcoder2" => return Ok("starcoder"),
            "command-r" | "cohere2" => return Ok("command-r"),
            "dbrx" => return Ok("dbrx"),
            "cohere2moe" => return Ok("cohere2moe"),
            "falcon-h1" => return Ok("falcon-h1"),
            "bailingmoe" => return Ok("bailingmoe"),
            "bailingmoe2" => return Ok("bailingmoe2"),
            "minimax-m2" => return Ok("minimax-m2"),
            "deepseek_v3" => return Ok("deepseek-v3"),
            "glm4_moe_lite" => return Ok("glm4"),
            "refact" => return Ok("refact"),
            "jais" => return Ok("jais"),
            "lfm2" | "lfm2moe" => return Ok("lfm2"),
            "hunyuan-dense" => return Ok("hunyuan-dense"),
            "hunyuan-moe" => return Ok("hunyuan"),
            "glm4" | "glm4moe" => return Ok("glm4"),
            "qwen35" | "qwen35moe" => return Ok("qwen35"),
            "qwen" | "qwen3next" => return Ok("qwen2"),
            "codeshell" => return Ok("codeshell"),
            "mpt" => return Ok("mpt"),
            "jais2" => return Ok("jais-2"),
            "olmo" | "olmo2" | "olmoe" if digits => return Ok("olmo"),
            _ => (),
        }
    }
    if let Some(regex) = pattern {
        ensure!(byte_level, "Expected ByteLevel after split");
        if regex.contains(r"\p{N}{1,3}") {
            return Ok("llama-bpe");
        }
        if regex.contains(r"\p{N}|") || regex.contains(r"\p{N}{1}|") {
            return Ok("qwen2");
        }
        bail!("Unsupported byte-level tokenizer pattern");
    }
    if digits && byte_level {
        return Ok("smollm");
    }
    if pre.is_null() && matches!(arch, "qwen35" | "qwen35moe") {
        return Ok("qwen35");
    }
    if pre.is_null()
        && matches!(
            arch,
            "qwen" | "qwen3next" | "qwen2" | "qwen3" | "qwen2moe" | "qwen3moe"
        )
    {
        return Ok("qwen2");
    }
    Ok("gpt-2")
}

fn default_template(x: &Json) -> Option<&str> {
    x.as_str()
        .or_else(|| x["default"].as_str())
        .or_else(|| x.as_array()?.iter().find(|v| v["name"] == "default")?["template"].as_str())
}

fn gemma_specials(
    vocab: &mut Vocab,
    meta: &mut std::collections::BTreeMap<String, Value>,
    fourth: bool,
) {
    // Use the actual vocabulary order (CodeGemma and instruction fine-tunes
    // can assign different IDs to these pieces).
    for (id, token) in vocab.tokens.iter().enumerate() {
        let key = match token.as_str() {
            "<end_of_turn>" if !fourth => "eot",
            "<turn|>" if fourth => "eot",
            "<|fim_prefix|>" => "fim_pre",
            "<|fim_suffix|>" => "fim_suf",
            "<|fim_middle|>" => "fim_mid",
            "<|file_separator|>" => "fim_sep",
            // The chat parser needs the literal tool and channel delimiters.
            "<|channel>" | "<channel|>" | "<|tool_call>" | "<tool_call|>" | "<|tool_response>"
            | "<tool_response|>" | "<|\"|>"
                if fourth =>
            {
                vocab.types[id] = USER;
                continue;
            }
            _ => continue,
        };
        vocab.types[id] = CONTROL;
        meta.insert(
            format!("tokenizer.ggml.{key}_token_id"),
            Value::U32(id as u32),
        );
    }
}

// The custom PLaMo vocabulary is ordered by line, with no merge table.
fn plamo_vocab(vocab: &mut Vocab, raw: &[u8]) -> Result<()> {
    for (id, line) in std::str::from_utf8(raw)?
        .lines()
        .filter(|s| !s.trim().is_empty())
        .enumerate()
    {
        let row: Json = serde_json::from_str(line)?;
        let text = row[0].as_str().context("Missing PLaMo token")?;
        let score = row[1].as_f64().context("Missing PLaMo score")? as f32;
        ensure!(score.is_finite(), "Invalid PLaMo score");
        let kind = match row[2].as_str() {
            Some("UNKNOWN") => UNKNOWN,
            Some("CONTROL") => CONTROL,
            Some("BYTE") => BYTE,
            Some("UNUSED") => UNUSED,
            _ if text.starts_with("<|plamo:") && text.ends_with("|>") => CONTROL,
            _ => NORMAL,
        };
        vocab.put(id, text, kind, score)?;
    }
    Ok(())
}

// The PLaMo tokenizer in llama.cpp uses zero as the missing-byte
// sentinel. A missing entry prevents initialization even for plain ASCII.
fn validate_plamo_bytes(vocab: &Vocab) -> Result<()> {
    let mut found = [false; 256];
    for (token, &kind) in vocab.tokens.iter().zip(&vocab.types).skip(1) {
        if kind != BYTE {
            continue;
        }
        let hex = token
            .strip_prefix("<0x")
            .and_then(|s| s.strip_suffix('>'))
            .filter(|s| s.len() == 2 && s.bytes().all(|b| b.is_ascii_hexdigit()))
            .context("Malformed PLaMo byte token")?;
        found[u8::from_str_radix(hex, 16)? as usize] = true;
    }
    if let Some(id) = found.iter().position(|present| !present) {
        bail!("Missing PLaMo byte token <0x{id:02X}>");
    }
    Ok(())
}

pub fn add(dir: &Path, config: &Json, plan: &mut Plan) -> Result<()> {
    let mut vocab = Vocab::new(plan.vocab)?;
    let settings = optional(dir, "tokenizer_config.json")?;
    let plamo = plan.arch == "plamo3";
    ensure!(
        !plamo || settings.is_object(),
        "Missing PLaMo tokenizer configuration"
    );
    ensure!(
        (settings["auto_map"].is_null()
            || (settings["auto_map"].is_object()
                && settings["auto_map"].get("AutoTokenizer").is_some()
                && (plamo || dir.join("tokenizer.json").is_file())))
            && settings["custom_pipelines"].is_null(),
        "Custom tokenizer code is unsupported"
    );
    let specials = optional(dir, "special_tokens_map.json")?;
    let added = optional(dir, "added_tokens.json")?;
    let file = dir.join("tokenizer.json");
    let tokenizer = if !plamo && file.try_exists()? {
        json(&file, BIG)?
    } else {
        Json::Null
    };
    let model = &tokenizer["model"];
    let sp_path = dir.join("tokenizer.model");
    let hrm = plan.arch == "hrm_text";
    ensure!(
        !hrm || !tokenizer.is_null(),
        "HRM-Text requires a BPE tokenizer.json"
    );
    let gemma4 = plan.arch == "gemma4";
    let gemma = matches!(plan.arch.as_str(), "gemma" | "gemma2" | "gemma3") || gemma4;
    ensure!(
        !gemma4 || model["byte_fallback"] == true,
        "Gemma 4 requires its byte-fallback BPE tokenizer.json"
    );
    let sp_file = !gemma4 && !plamo && sp_path.try_exists()?;
    // A byte-level BPE may also declare byte fallback. Keep the byte-level
    // merges and the runtime pre-tokenizer on these layouts.
    let byte_bpe = hrm || plan.arch == "bienenelfe1";
    let sp = !byte_bpe
        && (model["byte_fallback"] == true
            || ((tokenizer.is_null() || gemma || plan.arch == "jamba") && sp_file));
    let mut pre = "default";
    let meta = &mut plan.metadata;
    if plamo {
        plamo_vocab(&mut vocab, &read_bytes(&dir.join("tokenizer.jsonl"), BIG)?)?;
        if let Some(id) = vocab.tokens.iter().position(|t| t == "<|plamo:op|>") {
            meta.insert("tokenizer.ggml.eot_token_id".into(), Value::U32(id as u32));
        }
    } else if sp && sp_file {
        let pieces = sentencepiece::read(&read_bytes(&sp_path, 32 << 20)?)?;
        for (id, (s, score, kind)) in pieces.into_iter().enumerate() {
            vocab.put(id, &s, kind, score)?;
        }
    } else {
        let separate;
        let table = if tokenizer.is_null() {
            separate = json(&dir.join("vocab.json"), BIG)?;
            &separate
        } else {
            ensure!(
                model["type"] == "BPE"
                    || (model["type"].is_null()
                        && model["vocab"].is_object()
                        && model["merges"].is_array()),
                "Expected a BPE tokenizer"
            );
            &model["vocab"]
        };
        for (s, raw) in table.as_object().context("Invalid BPE vocabulary")? {
            let id = index(raw)?;
            let kind = if sp
                && s.len() == 6
                && s.starts_with("<0x")
                && s.ends_with('>')
                && s.as_bytes()[3..5].iter().all(u8::is_ascii_hexdigit)
            {
                BYTE
            } else {
                NORMAL
            };
            vocab.put(id, s, kind, -(id as f32))?;
        }
        if !sp || gemma4 {
            pre = if gemma4 || hrm {
                "gemma4"
            } else {
                // Different model classes can share one runtime architecture.
                let family = match config["model_type"].as_str() {
                    Some(v @ ("deepseek_v3" | "glm4_moe_lite")) => v,
                    _ => &plan.arch,
                };
                pretokenizer(&tokenizer, family)?
            };
            let merges: Vec<String> = if tokenizer.is_null() {
                String::from_utf8(read_bytes(&dir.join("merges.txt"), BIG)?)?
                    .lines()
                    .filter(|s| !s.is_empty() && !s.starts_with("#version:"))
                    .map(str::to_owned)
                    .collect()
            } else {
                model["merges"]
                    .as_array()
                    .context("Missing BPE merges")?
                    .iter()
                    .map(merge)
                    .collect::<Result<_>>()?
            };
            ensure!(
                !merges.is_empty() && merges.len() <= 2_000_000,
                "Invalid BPE merges"
            );
            meta.insert("tokenizer.ggml.merges".into(), Value::Strings(merges));
        }
    }
    for item in tokenizer["added_tokens"].as_array().into_iter().flatten() {
        vocab.added(index(&item["id"])?, item)?;
    }
    for (s, n) in added.as_object().into_iter().flatten() {
        vocab.put(index(n)?, s, USER, -1000.)?;
    }
    for (id, item) in settings["added_tokens_decoder"]
        .as_object()
        .into_iter()
        .flatten()
    {
        vocab.added(id.parse()?, item)?;
    }
    let mut has_bos = false;
    for (key, dest) in [
        ("bos", "bos"),
        ("eos", "eos"),
        ("pad", "padding"),
        ("unk", "unknown"),
        ("sep", "seperator"),
    ] {
        if key == "sep" && !plamo {
            continue;
        }
        let label = format!("{key}_token");
        let named = content(&settings[&label]).or_else(|| content(&specials[&label]));
        let num = &config[format!("{label}_id")];
        let id = if let Some(s) = named {
            vocab
                .tokens
                .iter()
                .position(|v| v == s)
                .with_context(|| format!("Missing {label} in vocabulary"))?
        } else if key == "pad" && num.as_i64() == Some(-1) {
            continue;
        } else if !num.is_null() {
            index(if num.is_array() { &num[0] } else { num })?
        } else {
            continue;
        };
        ensure!(
            id < plan.vocab && !vocab.tokens[id].is_empty(),
            "Invalid {label} ID"
        );
        if key == "bos" {
            has_bos = true;
        }
        if key == "unk" {
            vocab.types[id] = UNKNOWN;
        } else if vocab.types[id] != UNKNOWN {
            vocab.types[id] = CONTROL;
        }
        meta.insert(
            format!("tokenizer.ggml.{dest}_token_id"),
            Value::U32(id as u32),
        );
    }
    let end_of_turn = match plan.arch.as_str() {
        "beam" => vocab.tokens.iter().position(|v| v == "<|return|>"),
        "ricursive" => config["eos_token_id"]
            .as_array()
            .and_then(|ids| ids.iter().find(|id| **id != config["bos_token_id"]))
            .map(index)
            .transpose()?,
        _ => None,
    };
    if let Some(id) = end_of_turn {
        ensure!(
            id < plan.vocab && !vocab.tokens[id].is_empty(),
            "Invalid end-of-turn token"
        );
        vocab.types[id] = CONTROL;
        meta.insert("tokenizer.ggml.eot_token_id".into(), Value::U32(id as u32));
    }
    if plan.arch == "hunyuan-dense" && !config["eod_token_id"].is_null() {
        let id = index(&config["eod_token_id"])?;
        ensure!(
            id < plan.vocab && !vocab.tokens[id].is_empty(),
            "Invalid end-of-document token"
        );
        vocab.types[id] = CONTROL;
        meta.insert("tokenizer.ggml.eos_token_id".into(), Value::U32(id as u32));
    }
    if plan.arch == "glm4" {
        for (tok, keys) in [
            ("<|endoftext|>", &["bos", "eos", "unknown"][..]),
            ("<|user|>", &["eot"][..]),
        ] {
            if let Some(id) = vocab.tokens.iter().position(|v| v == tok) {
                vocab.types[id] = CONTROL;
                for key in keys {
                    meta.insert(
                        format!("tokenizer.ggml.{key}_token_id"),
                        Value::U32(id as u32),
                    );
                }
                has_bos |= keys.contains(&"bos");
            }
        }
    }
    if gemma {
        gemma_specials(&mut vocab, meta, gemma4);
    }
    vocab.finish()?;
    if plamo {
        validate_plamo_bytes(&vocab)?;
    }
    if plan.arch == "chatglm" {
        pre = if sp {
            "chatglm-spm"
        } else if config["model_type"] == "glm" {
            "glm4"
        } else {
            "chatglm-bpe"
        };
    }
    let add_bos = gemma4
        || hrm
        || plan.arch == "nemotron_h"
        || settings["add_bos_token"]
            .as_bool()
            .unwrap_or(plan.arch != "chatglm" && has_bos && (sp || pre == "llama-bpe"));
    ensure!(!add_bos || has_bos, "Missing BOS token");
    meta.insert("tokenizer.ggml.add_bos_token".into(), Value::Bool(add_bos));
    meta.insert(
        "tokenizer.ggml.add_eos_token".into(),
        Value::Bool(settings["add_eos_token"].as_bool().unwrap_or(false)),
    );
    meta.insert(
        "tokenizer.ggml.model".into(),
        Value::Str(
            (if plamo {
                "plamo2"
            } else if gemma4 {
                "gemma4"
            } else if sp {
                "llama"
            } else {
                "gpt2"
            })
            .into(),
        ),
    );
    meta.insert("tokenizer.ggml.pre".into(), Value::Str(pre.into()));
    meta.insert("tokenizer.ggml.tokens".into(), Value::Strings(vocab.tokens));
    meta.insert("tokenizer.ggml.token_type".into(), Value::Ints(vocab.types));
    if sp || plamo {
        meta.insert("tokenizer.ggml.scores".into(), Value::Floats(vocab.scores));
        meta.insert(
            "tokenizer.ggml.add_space_prefix".into(),
            Value::Bool(
                !plamo
                    && !gemma
                    && (plan.arch != "jamba" || sp_file)
                    && settings["add_prefix_space"].as_bool().unwrap_or(true),
            ),
        );
    }
    let path = dir.join("chat_template.jinja");
    let template = if path.try_exists()? {
        Some(String::from_utf8(read_bytes(&path, SMALL)?)?)
    } else {
        default_template(&settings["chat_template"]).map(str::to_owned)
    };
    if let Some(s) = template.filter(|s| !s.trim().is_empty()) {
        meta.insert("tokenizer.chat_template".into(), Value::Str(s));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn byte_level_overrides_keep_the_runtime_splitters() {
        let tok = json!({"pre_tokenizer":{"type":"Sequence","pretokenizers":[
            {"type":"Split","pattern":{"Regex":r"\p{N}{1,3}"},"behavior":"Isolated"},
            {"type":"ByteLevel","use_regex":false}
        ]}});
        for (arch, pre) in [
            ("bienenelfe1", "qwen2"),
            ("flint", "flint"),
            ("domynedge", "domyn-edge"),
            ("lfm3", "llama-bpe"),
            ("ricursive", "llama-bpe"),
        ] {
            assert_eq!(pretokenizer(&tok, arch).unwrap(), pre);
        }
    }

    #[test]
    fn sequential_splits_select_matching_byte_level_vocabularies() {
        let split =
            |expr: &str| json!({"type":"Split","pattern":{"Regex":expr},"behavior":"Isolated"});
        let wrap =
            |steps: Vec<Json>| json!({"pre_tokenizer":{"type":"Sequence","pretokenizers":steps}});
        let digits = json!({"type":"Digits","individual_digits":true});
        let byte = json!({"type":"ByteLevel","use_regex":false});
        let mut v = vec![
            split("[\r\n]"),
            split(r"\s?\p{L}+"),
            split(r"\s?\p{P}+"),
            split("other"),
            digits,
            byte,
        ];
        assert_eq!(
            pretokenizer(&wrap(v.clone()), "deepseek2").unwrap(),
            "deepseek-coder"
        );
        v.insert(3, split(r"\s+$"));
        assert_eq!(
            pretokenizer(&wrap(v.clone()), "deepseek2").unwrap(),
            "deepseek-llm"
        );
        assert!(pretokenizer(&wrap(v), "llama").is_err());
        let falcon = wrap(vec![
            json!({"type":"Punctuation","behavior":"Contiguous"}),
            json!({"type":"ByteLevel","use_regex":true}),
            json!({"type":"Digits","individual_digits":false}),
            split("[0-9][0-9][0-9]"),
        ]);
        assert_eq!(pretokenizer(&falcon, "falcon").unwrap(), "falcon");
        assert!(pretokenizer(&falcon, "deepseek").is_err());
    }

    #[test]
    fn gemma_specials_preserve_ids_and_render_parser_delimiters() {
        let mut v = Vocab::new(5).unwrap();
        let mut meta = std::collections::BTreeMap::new();
        v.put(1, "<end_of_turn>", NORMAL, 0.).unwrap();
        v.put(2, "<|fim_middle|>", NORMAL, 0.).unwrap();
        v.put(3, "<turn|>", NORMAL, 0.).unwrap();
        v.put(4, "<|channel>", CONTROL, 0.).unwrap();
        gemma_specials(&mut v, &mut meta, false);
        assert!(matches!(meta["tokenizer.ggml.eot_token_id"], Value::U32(1)));
        assert!(matches!(
            meta["tokenizer.ggml.fim_mid_token_id"],
            Value::U32(2)
        ));
        assert_eq!(v.types[4], CONTROL);
        gemma_specials(&mut v, &mut meta, true);
        assert!(matches!(meta["tokenizer.ggml.eot_token_id"], Value::U32(3)));
        assert_eq!(v.types[4], USER);
    }

    #[test]
    fn plamo_requires_all_bytes_at_nonzero_ids() {
        let mut v = Vocab::new(257).unwrap();
        for n in 0..256 {
            v.put(n + 1, &format!("<0x{n:02X}>"), BYTE, -1.).unwrap();
        }
        validate_plamo_bytes(&v).unwrap();
        v.types.swap(0, 1);
        v.tokens.swap(0, 1);
        assert!(validate_plamo_bytes(&v).is_err());
    }

    #[test]
    fn plamo_lines_preserve_ids_and_scores() {
        let mut v = Vocab::new(5).unwrap();
        plamo_vocab(
            &mut v,
            br#"["<unk>",-1,"UNKNOWN"]

["<|plamo:op|>",0]
["word",-1.5,"NORMAL"]
["<0x41>",0,"BYTE"]"#,
        )
        .unwrap();
        v.finish().unwrap();
        assert_eq!(v.types, [UNKNOWN, CONTROL, NORMAL, BYTE, UNUSED]);
        assert_eq!(v.scores[2], -1.5);
        assert!(plamo_vocab(&mut Vocab::new(1).unwrap(), br#"["bad"]"#).is_err());
    }
    #[test]
    fn merges_and_id_collisions() {
        assert_eq!(
            merge(&json!(["aa", "bb"])).unwrap(),
            merge(&json!("aa bb")).unwrap()
        );
        let mut vocab = Vocab::new(4).unwrap();
        vocab.put(0, "a", NORMAL, 0.).unwrap();
        vocab.put(2, "<end>", CONTROL, -1.).unwrap();
        assert!(vocab.put(2, "<other>", NORMAL, 0.).is_err());
        assert!(vocab.put(4, "x", NORMAL, 0.).is_err());
        vocab.finish().unwrap();
        assert_eq!(vocab.types, [NORMAL, UNUSED, CONTROL, UNUSED]);
    }
}
