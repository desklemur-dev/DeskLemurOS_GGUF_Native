// SPDX-License-Identifier: MIT
// Copyright (c) 2026 desklemur-dev

//! Metadata-only inventory. Tensor bytes stay on disk until the writer asks
//! for them. The caller stages approved filenames (possibly as symlinks).
use anyhow::{bail, ensure, Context, Result};
use serde::{de, Deserialize, Deserializer};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::Read,
    path::{Path, PathBuf},
};

mod pytorch;

const MAX_HEADER: u64 = 16 << 20;
// A 48-layer model with 512 unstacked experts already has 73,728 MLP tensors.
const MAX_TENSORS: usize = 131_072;
const MAX_SHARDS: usize = 1024;
const MAX_RANK: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
pub enum Dtype {
    F32,
    F16,
    BF16,
}

impl Dtype {
    pub fn size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Tensor {
    pub path: PathBuf,
    pub offset: u64,
    pub shape: Vec<usize>,
    pub dtype: Dtype,
}

type Tensors = BTreeMap<String, Tensor>;

fn elements(shape: &[usize]) -> Result<usize> {
    ensure!(
        shape.len() <= MAX_RANK && !shape.contains(&0),
        "Invalid tensor shape"
    );
    shape.iter().try_fold(1usize, |n, d| {
        n.checked_mul(*d).context("Tensor shape overflow")
    })
}

// Do not let a duplicate JSON key hide another tensor or change its shard.
fn unique_map<'de, D, V>(deserializer: D) -> Result<BTreeMap<String, V>, D::Error>
where
    D: Deserializer<'de>,
    V: Deserialize<'de>,
{
    struct Visitor<V>(std::marker::PhantomData<V>);
    impl<'de, V: Deserialize<'de>> de::Visitor<'de> for Visitor<V> {
        type Value = BTreeMap<String, V>;
        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("a tensor map with unique names")
        }
        fn visit_map<M: de::MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
            let mut result = BTreeMap::new();
            while let Some((key, value)) = map.next_entry::<String, V>()? {
                if key.is_empty()
                    || key.len() > 1024
                    || result.len() >= MAX_TENSORS
                    || result.insert(key, value).is_some()
                {
                    return Err(de::Error::custom("Invalid or duplicate tensor key"));
                }
            }
            Ok(result)
        }
    }
    deserializer.deserialize_map(Visitor(std::marker::PhantomData))
}

#[derive(Deserialize)]
struct Index {
    #[serde(deserialize_with = "unique_map")]
    weight_map: BTreeMap<String, String>,
}

#[derive(Deserialize)]
struct SafeInfo {
    dtype: Dtype,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

fn safetensors(path: &Path) -> Result<Tensors> {
    let mut file = File::open(path)?;
    let size = file.metadata()?.len();
    let mut len = [0; 8];
    file.read_exact(&mut len)?;
    let header = u64::from_le_bytes(len);
    ensure!(
        header <= MAX_HEADER && header + 8 <= size,
        "Invalid safetensors header size"
    );
    let mut bytes = vec![0; header as usize];
    file.read_exact(&mut bytes)?;
    let mut de = serde_json::Deserializer::from_slice(&bytes);
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Entry {
        Tensor(SafeInfo),
        Metadata(BTreeMap<String, String>),
    }
    let entries: BTreeMap<String, Entry> = unique_map(&mut de)?;
    de.end()?;
    let mut result = BTreeMap::new();
    let mut spans = Vec::new();
    let data = 8 + header;
    for (name, entry) in entries {
        let info = match entry {
            Entry::Metadata(metadata) if name == "__metadata__" => {
                drop(metadata);
                continue;
            }
            Entry::Tensor(info) if name != "__metadata__" => info,
            _ => bail!("Invalid safetensors entry {name}"),
        };
        let [start, end] = info.data_offsets;
        let bytes = elements(&info.shape)?
            .checked_mul(info.dtype.size())
            .context("Tensor size overflow")?;
        ensure!(
            end <= size - data && end.checked_sub(start) == Some(bytes as u64),
            "Invalid data extent for {name}"
        );
        spans.push((start, end));
        result.insert(
            name,
            Tensor {
                path: path.to_owned(),
                offset: data + start,
                shape: info.shape,
                dtype: info.dtype,
            },
        );
    }
    spans.sort_unstable();
    let mut cursor = 0;
    for (start, end) in spans {
        ensure!(
            cursor == start,
            "Overlapping or non-contiguous tensor ranges"
        );
        cursor = end;
    }
    ensure!(
        cursor == size - data,
        "Trailing bytes after safetensors data"
    );
    Ok(result)
}

pub fn inventory(root: &Path) -> Result<Tensors> {
    let mut names = BTreeSet::new();
    for entry in fs::read_dir(root)? {
        let name = entry?.file_name();
        let name = name.to_string_lossy();
        if matches!(
            name.as_ref(),
            "model.safetensors"
                | "pytorch_model.bin"
                | "model.safetensors.index.json"
                | "pytorch_model.bin.index.json"
        ) || (name.starts_with("model-") && name.ends_with(".safetensors"))
            || (name.starts_with("pytorch_model-") && name.ends_with(".bin"))
        {
            ensure!(names.len() < 2 * (MAX_SHARDS + 1), "Too many weight files");
            names.insert(name.into_owned());
        }
    }
    let (prefix, ext, read): (_, _, fn(&Path) -> Result<Tensors>) =
        if names.iter().any(|s| s.starts_with("model")) {
            names.retain(|s| s.starts_with("model"));
            ("model", "safetensors", safetensors)
        } else {
            ("pytorch_model", "bin", pytorch::inventory)
        };
    let single = format!("{prefix}.{ext}");
    let index = format!("{single}.index.json");
    if names.remove(&index) {
        let file = File::open(root.join(index))?;
        ensure!(
            file.metadata()?.len() <= MAX_HEADER,
            "Shard index too large"
        );
        let Index { weight_map } = serde_json::from_reader(file.take(MAX_HEADER))?;
        let count = names.len();
        ensure!(count > 0 && count <= MAX_SHARDS, "Invalid shard count");
        let mut result = BTreeMap::new();
        for n in 1..=count {
            // Generate every basename locally. No path from the index is opened.
            let name = format!("{prefix}-{n:05}-of-{count:05}.{ext}");
            ensure!(
                names.contains(&name),
                "Missing shard {name} or conflicting weight files"
            );
            let tensors =
                read(&root.join(&name)).with_context(|| format!("Invalid shard {name}"))?;
            ensure!(!tensors.is_empty(), "Empty shard {name}");
            for (key, tensor) in tensors {
                ensure!(
                    weight_map.get(&key) == Some(&name),
                    "Wrong shard or unexpected tensor {key}"
                );
                result.insert(key, tensor);
            }
        }
        ensure!(
            result.len() == weight_map.len(),
            "Shard index references missing tensors"
        );
        Ok(result)
    } else {
        ensure!(
            names.len() == 1 && names.contains(&single),
            "Expected {single} or a complete indexed shard set"
        );
        let tensors = read(&root.join(&single)).with_context(|| format!("Invalid {single}"))?;
        ensure!(!tensors.is_empty(), "Empty checkpoint");
        Ok(tensors)
    }
}

#[cfg(test)]
mod tests;
