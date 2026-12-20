// SPDX-License-Identifier: MIT
// Copyright (c) 2026 desklemur-dev

#![forbid(unsafe_code)]

mod classic;
mod decoders;
mod deepseek;
mod experts;
mod gemmas;
mod hybrid;
mod latent;
mod liquid;
mod model;
mod more_moe;
mod pinned_dense;
mod pinned_extra;
mod pinned_recurrent;
mod plamo;
mod sentencepiece;
mod source;
mod ssm;
mod tokenizer;
mod writer;

use anyhow::{bail, ensure, Context, Result};
use serde_json::Value as Json;
use std::{
    env,
    fs::File,
    io::Read,
    path::{Path, PathBuf},
};

#[derive(Debug)]
pub enum Value {
    U32(u32),
    F32(f32),
    Str(String),
    Bool(bool),
    Bools(Vec<bool>),
    U32s(Vec<u32>),
    Strings(Vec<String>),
    Ints(Vec<i32>),
    Floats(Vec<f32>),
}

fn read_bytes(path: &Path, limit: u64) -> Result<Vec<u8>> {
    let file = File::open(path).with_context(|| format!("Opening {}", path.display()))?;
    ensure!(file.metadata()?.is_file(), "Expected a regular file");
    let mut data = Vec::new();
    file.take(limit + 1).read_to_end(&mut data)?;
    ensure!(
        data.len() as u64 <= limit,
        "{} exceeds its size limit",
        path.display()
    );
    Ok(data)
}

fn json(path: &Path, limit: u64) -> Result<Json> {
    serde_json::from_slice(&read_bytes(path, limit)?)
        .with_context(|| format!("Reading {}", path.display()))
}

// Some Python Mamba exporters serialize the default unbounded time step
// with a bare Infinity. Only accept that one upper bound in model configs.
// Tokenizer data, indexes and all other numeric fields remain strict JSON.
fn model_config(raw: &[u8]) -> Result<Json> {
    let error = match serde_json::from_slice(raw) {
        Ok(config) => return Ok(config),
        Err(e) => e,
    };
    if let Some((prefix, suffix)) = std::str::from_utf8(raw)?.split_once("Infinity") {
        if prefix.trim_end().ends_with(',') && suffix.trim_start().starts_with(']') {
            let quoted = format!(r#"{prefix}"Infinity"{suffix}"#);
            let c: Json = serde_json::from_str(&quoted)?;
            if matches!(
                c["model_type"].as_str(),
                Some("mamba2" | "granitemoehybrid" | "bamba" | "falcon_h1" | "nemotron_h")
            ) && c["time_step_limit"]
                .as_array()
                .is_some_and(|a| a.len() == 2 && a[0].as_f64() == Some(0.) && a[1] == "Infinity")
            {
                return Ok(c);
            }
        }
    }
    Err(error.into())
}

#[test]
fn only_unbounded_mamba_time_steps_permit_infinity() {
    assert!(model_config(br#"{"model_type":"mamba2","time_step_limit":[0.0, Infinity]}"#).is_ok());
    assert!(model_config(br#"{"model_type":"mamba2","time_step_limit":[1, Infinity]}"#).is_err());
    assert!(model_config(br#"{"model_type":"mamba2","extra":[0, Infinity]}"#).is_err());
    assert!(model_config(br#"{"model_type":"llama","time_step_limit":[0, Infinity]}"#).is_err());
    assert_eq!(
        model_config(br#"{"name":"Infinity"}"#).unwrap()["name"],
        "Infinity"
    );
}

fn convert(dir: &Path, out: &Path, name: String) -> Result<()> {
    let config = model_config(&read_bytes(&dir.join("config.json"), 8 << 20)?)
        .context("Reading config.json")?;
    let tensors = source::inventory(dir)?;
    let mut plan = model::plan(&config, &tensors)?;
    tokenizer::add(dir, &config, &mut plan)?;
    let meta = &mut plan.metadata;
    // The bundled llama.cpp vocabulary loader applies special-token attributes
    // by model name. Report incomplete Phi-3 vocabularies before creating a file.
    let lower = name.to_ascii_lowercase();
    if lower.contains("phi-3") || lower.contains("phi3") {
        if let Some(Value::Strings(tokens)) = meta.get("tokenizer.ggml.tokens") {
            for required in ["</s>", "<unk>", "<s>", "<|endoftext|>"] {
                ensure!(
                    tokens.iter().any(|s| s == required),
                    "Missing Phi-3 token {required}"
                );
            }
        }
    }
    meta.insert("general.name".into(), Value::Str(name));
    meta.insert("general.type".into(), Value::Str("model".into()));
    meta.insert("general.alignment".into(), Value::U32(32));
    meta.insert("general.file_type".into(), Value::U32(7));
    meta.insert("general.quantization_version".into(), Value::U32(2));
    let mut file = File::options()
        .write(true)
        .create_new(true)
        .open(out)
        .with_context(|| format!("Creating {}", out.display()))?;
    let result = writer::write(&mut file, &plan, &tensors).and_then(|_| Ok(file.sync_all()?));
    drop(file);
    if result.is_err() {
        let _ = std::fs::remove_file(out);
    }
    result
}

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let first = args
        .next()
        .context("Expected a Hugging Face model directory")?;
    if first == "--help" || first == "-h" {
        println!("desklemur-gguf <model-directory> --outfile <new-file.gguf> [--outtype q8_0] [--model-name <name>]");
        println!(
            "desklemur-gguf --print-supported-models | --print-model-registry | --version | --help"
        );
        return Ok(());
    }
    if first == "--print-model-registry" {
        println!(
            "{}",
            serde_json::to_string(&model::registry().collect::<Vec<_>>())?
        );
        return Ok(());
    }
    if first == "--print-supported-models" {
        println!("TEXT models:");
        for (class, _, _) in model::registry() {
            println!("- {class}");
        }
        return Ok(());
    }
    if first == "--version" {
        println!("desklemur-gguf {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    let dir = PathBuf::from(first);
    let mut output = None;
    let mut name = None;
    while let Some(arg) = args.next() {
        let value = args.next().context("Missing argument value")?;
        match arg.to_str() {
            Some("--outfile") => output = Some(PathBuf::from(value)),
            Some("--outtype") => ensure!(value == "q8_0", "Only q8_0 is supported"),
            Some("--model-name") => name = Some(value.to_string_lossy().into_owned()),
            _ => bail!("Unrecognized option {arg:?}"),
        }
    }
    let name = name.unwrap_or_else(|| {
        dir.file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned()
    });
    convert(&dir, &output.context("Missing --outfile")?, name)
}
