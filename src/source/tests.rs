// SPDX-License-Identifier: MIT
// Copyright (c) 2026 desklemur-dev

use super::*;
use std::{
    io::{Seek, SeekFrom, Write},
    sync::atomic::{AtomicUsize, Ordering},
};
use zip::{write::SimpleFileOptions, CompressionMethod, ZipWriter};

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "desklemur-inventory-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn safe(path: &Path, header: &str, data: &[u8]) {
    let mut out = File::create(path).unwrap();
    out.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
    out.write_all(header.as_bytes()).unwrap();
    out.write_all(data).unwrap();
}

// Hand-encoded protocol 2 state dictionary. A 2x2 weight starts one
// element into a shared storage so an off-by-one is visible on read.
fn pickle(name: &str, stride: u8) -> Vec<u8> {
    let mut bytes = b"\x80\x02}q\x00(X".to_vec();
    bytes.extend_from_slice(&(name.len() as u32).to_le_bytes());
    bytes.extend_from_slice(name.as_bytes());
    bytes.extend_from_slice(b"ctorch._utils\n_rebuild_tensor_v2\n((X\x07\0\0\0storage");
    bytes.extend_from_slice(b"ctorch\nHalfStorage\nX\x01\0\0\0\x30X\x03\0\0\0cpuK\x05tQ");
    bytes.extend_from_slice(b"K\x01K\x02K\x02\x86K");
    bytes.push(stride);
    bytes.extend_from_slice(b"K\x01\x86\x89ccollections\nOrderedDict\n)RtRu.");
    bytes
}

fn torch(path: &Path, bytes: &[u8], data: &[u8]) {
    let mut zip = ZipWriter::new(File::create(path).unwrap());
    let options = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
    for (name, entry) in [
        ("archive/data.pkl", bytes),
        ("archive/data/0", data),
        ("archive/byteorder", &b"little"[..]),
    ] {
        zip.start_file(name, options).unwrap();
        zip.write_all(entry).unwrap();
    }
    zip.finish().unwrap();
}

#[test]
fn torch_storage_view_and_unsupported_inputs() {
    let dir = Temp::new();
    let path = dir.0.join("pytorch_model.bin");
    torch(&path, &pickle("weight", 2), &[0, 0, 1, 2, 3, 4, 5, 6, 7, 8]);
    let tensors = inventory(&dir.0).unwrap();
    let tensor = &tensors["weight"];
    assert_eq!(tensor.shape, [2, 2]);
    assert_eq!(tensor.dtype, Dtype::F16);
    let mut file = File::open(&tensor.path).unwrap();
    file.seek(SeekFrom::Start(tensor.offset)).unwrap();
    let mut bytes = [0; 8];
    file.read_exact(&mut bytes).unwrap();
    assert_eq!(bytes, [1, 2, 3, 4, 5, 6, 7, 8]);
    torch(&path, &pickle("x", 1), &[0; 10]);
    assert!(inventory(&dir.0).is_err());
    torch(&path, &pickle("x", 2), &[0; 8]);
    assert!(inventory(&dir.0).is_err());
    torch(&path, b"\x80\x02cbuiltins\nprint\n)R.", &[]);
    assert!(format!("{:#}", inventory(&dir.0).unwrap_err()).contains("Unsupported pickle global"));
}

#[test]
fn safetensors_rejects_duplicate_keys_and_bad_extents() {
    let dir = Temp::new();
    let path = dir.0.join("model.safetensors");
    let entry = r#""a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}"#;
    safe(&path, &format!("{{{entry},{entry}}}"), &[0; 4]);
    assert!(inventory(&dir.0).is_err());
    safe(&path, &format!("{{{entry}}}"), &[0; 3]);
    assert!(inventory(&dir.0).is_err());
    safe(&path, &format!("{{{entry}}}"), &[0; 4]);
    assert_eq!(inventory(&dir.0).unwrap()["a"].dtype, Dtype::F32);
}

#[test]
fn indexed_shards_must_match_each_tensor() {
    for (prefix, ext) in [("model", "safetensors"), ("pytorch_model", "bin")] {
        let dir = Temp::new();
        let index = dir.0.join(format!("{prefix}.{ext}.index.json"));
        let mut map = BTreeMap::new();
        for (n, key) in [(1, "a"), (2, "b")] {
            let name = format!("{prefix}-{n:05}-of-00002.{ext}");
            let path = dir.0.join(&name);
            if ext == "bin" {
                torch(&path, &pickle(key, 2), &[0; 10]);
            } else {
                safe(
                    &path,
                    &format!(
                        r#"{{"__metadata__":{{"format":"pt"}},"{key}":{{"dtype":"BF16","shape":[5],"data_offsets":[0,10]}}}}"#
                    ),
                    &[0; 10],
                );
            }
            map.insert(key, name);
        }
        let write = |weights: &BTreeMap<_, _>| {
            fs::write(
                &index,
                serde_json::json!({"weight_map": weights}).to_string(),
            )
            .unwrap();
        };
        write(&map);
        assert_eq!(inventory(&dir.0).unwrap().len(), 2);
        map.insert("a", map["b"].clone());
        write(&map);
        assert!(inventory(&dir.0).is_err());
        map.insert("a", "../other.bin".to_owned());
        write(&map);
        assert!(inventory(&dir.0).is_err());
    }
}

// Build the same small decoder in all four wire layouts with no runtime
// dependence on Python or external model files.
fn fixture_part(path: &Path, entries: &[(String, Vec<usize>)], bin: bool) {
    let mut storage = Vec::new();
    let mut header = serde_json::Map::new();
    let mut state = b"\x80\x02}(".to_vec();
    for (name, shape) in entries {
        let offset = storage.len();
        let len: usize = shape.iter().product();
        for i in 0..len {
            let x = half::f16::from_f32(((i % 43) as f32 - 21.) * 0.01);
            storage.extend(x.to_le_bytes());
        }
        header.insert(
            name.clone(),
            serde_json::json!({
                "dtype":"F16", "shape":shape, "data_offsets":[offset,storage.len()]
            }),
        );
    }
    if !bin {
        safe(
            path,
            &serde_json::Value::Object(header).to_string(),
            &storage,
        );
        return;
    }
    let number = |buf: &mut Vec<u8>, n: usize| {
        buf.push(b'M');
        buf.extend(u16::try_from(n).unwrap().to_le_bytes());
    };
    for (name, shape) in entries {
        state.push(b'X');
        state.extend((name.len() as u32).to_le_bytes());
        state.extend(name.as_bytes());
        state.extend(b"ctorch._utils\n_rebuild_tensor_v2\n((X\x07\0\0\0storage");
        state.extend(b"ctorch\nHalfStorage\nX\x01\0\0\0\x30X\x03\0\0\0cpu");
        number(&mut state, storage.len() / 2);
        state.extend(b"tQ");
        let offsets = &header.get(name.as_str()).unwrap()["data_offsets"];
        number(&mut state, offsets[0].as_u64().unwrap() as usize / 2);
        state.push(b'(');
        for &dim in shape {
            number(&mut state, dim);
        }
        state.extend(b"t(");
        for i in 0..shape.len() {
            number(&mut state, shape[i + 1..].iter().product());
        }
        state.extend(b"t\x89ccollections\nOrderedDict\n)RtR");
    }
    state.extend(b"u.");
    torch(path, &state, &storage);
}

#[test]
fn four_checkpoint_layouts_write_identical_gguf() {
    let mut entries = vec![
        ("model.embed_tokens.weight".to_owned(), vec![4, 32]),
        ("model.norm.weight".to_owned(), vec![32]),
    ];
    for name in [
        "input_layernorm",
        "post_attention_layernorm",
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.down_proj",
        "mlp.up_proj",
        "mlp.gate_proj",
    ] {
        let shape = if name.ends_with("layernorm") {
            vec![32]
        } else {
            vec![32, 32]
        };
        entries.push((format!("model.layers.0.{name}.weight"), shape));
    }
    let mut results = Vec::new();
    for (prefix, ext) in [("model", "safetensors"), ("pytorch_model", "bin")] {
        for count in [1, 2] {
            let dir = Temp::new();
            let root = &dir.0;
            let cfg = serde_json::json!({
                "model_type":"llama","architectures":["LlamaForCausalLM"],
                "vocab_size":4,"hidden_size":32,"intermediate_size":32,
                "num_hidden_layers":1,"num_attention_heads":2,"tie_word_embeddings":true,
                "max_position_embeddings":256,"rms_norm_eps":1e-5,"eos_token_id":3
            });
            let tok = serde_json::json!({
                "model":{"type":"BPE","vocab":{"a":0,"b":1,"ab":2},"merges":[["a","b"]]},
                "added_tokens":[{"id":3,"content":"<end>","special":true}]
            });
            fs::write(root.join("config.json"), cfg.to_string()).unwrap();
            fs::write(root.join("tokenizer.json"), tok.to_string()).unwrap();
            let mut map = BTreeMap::new();
            for part in 0..count {
                let name = if count == 1 {
                    format!("{prefix}.{ext}")
                } else {
                    format!("{prefix}-{:05}-of-{count:05}.{ext}", part + 1)
                };
                let slice =
                    &entries[part * entries.len() / count..(part + 1) * entries.len() / count];
                fixture_part(&root.join(&name), slice, ext == "bin");
                for (key, _) in slice {
                    map.insert(key, name.clone());
                }
            }
            if count > 1 {
                fs::write(
                    root.join(format!("{prefix}.{ext}.index.json")),
                    serde_json::json!({"weight_map":map}).to_string(),
                )
                .unwrap();
            }
            let out = root.join("result.gguf");
            crate::convert(root, &out, "fixture".into()).unwrap();
            assert!(crate::convert(root, &out, "again".into()).is_err());
            let bytes = fs::read(out).unwrap();
            assert_eq!(&bytes[..8], b"GGUF\x03\0\0\0");
            assert_eq!(bytes.len() % 32, 0);
            results.push(bytes);
        }
    }
    assert!(results.windows(2).all(|pair| pair[0] == pair[1]));
}
