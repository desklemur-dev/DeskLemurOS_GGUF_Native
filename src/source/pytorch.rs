// SPDX-License-Identifier: MIT
// Copyright (c) 2026 desklemur-dev

//! Parse the data-only subset of torch.save ZIP state dictionaries. No
//! Python interpreter, module imports, constructors or pickle callbacks.
use super::{elements, Dtype, Tensor, Tensors, MAX_HEADER, MAX_RANK, MAX_TENSORS};
use anyhow::{bail, ensure, Context, Result};
use std::{
    collections::{BTreeMap, HashMap},
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
    rc::Rc,
    str,
};
use zip::{CompressionMethod, ZipArchive};

// ZipArchive reserves space for the number of central-directory records
// before exposing len(). Bound it first. torch.save uses a comment-free
// footer and may write ZIP64 even for a small checkpoint.
fn archive_entries(file: &mut File, size: u64) -> Result<usize> {
    ensure!(size >= 22, "Missing ZIP footer");
    let mut footer = [0u8; 22];
    file.seek(SeekFrom::End(-22))?;
    file.read_exact(&mut footer)?;
    ensure!(
        &footer[..4] == b"PK\x05\x06" && footer[20..] == [0, 0],
        "Expected a torch.save ZIP footer"
    );
    let mut fields = &footer[10..];
    let mut count = uint(&mut fields, 2)?;
    let mut directory_size = uint(&mut fields, 4)?;
    if size >= 42 {
        let mut locator = [0u8; 20];
        file.seek(SeekFrom::End(-42))?;
        file.read_exact(&mut locator)?;
        if &locator[..4] == b"PK\x06\x07" {
            let pos = uint(&mut &locator[8..], 8)?;
            ensure!(
                pos.checked_add(56 + 42) == Some(size),
                "Invalid torch ZIP64 locator"
            );
            let mut zip64 = [0u8; 56];
            file.seek(SeekFrom::Start(pos))?;
            file.read_exact(&mut zip64)?;
            ensure!(&zip64[..4] == b"PK\x06\x06", "Invalid ZIP64 footer");
            let mut fields = &zip64[32..];
            count = uint(&mut fields, 8)?;
            directory_size = uint(&mut fields, 8)?;
        }
    }
    ensure!(
        count <= (MAX_TENSORS + 16) as u64 && directory_size <= MAX_HEADER,
        "Excessive torch ZIP metadata"
    );
    Ok(count as usize)
}

pub(super) fn inventory(path: &Path) -> Result<Tensors> {
    let mut file = File::open(path)?;
    let file_size = file.metadata()?.len();
    let expected = archive_entries(&mut file, file_size)?;
    let mut zip = ZipArchive::new(file).context("Expected a torch.save ZIP checkpoint")?;
    ensure!(zip.len() == expected, "Duplicate or missing ZIP entries");
    let mut prefixes = zip.file_names().filter_map(|n| n.strip_suffix("/data.pkl"));
    let prefix = prefixes
        .next()
        .context("Missing torch data.pkl")?
        .to_owned();
    ensure!(
        prefix.len() <= 256 && !prefix.contains('/') && prefixes.next().is_none(),
        "Ambiguous torch archive"
    );
    drop(prefixes);
    let bytes = {
        let entry = zip.by_name(&format!("{prefix}/data.pkl"))?;
        ensure!(
            entry.compression() == CompressionMethod::Stored && entry.size() <= MAX_HEADER,
            "Invalid torch data.pkl"
        );
        let mut bytes = Vec::new();
        entry.take(MAX_HEADER + 1).read_to_end(&mut bytes)?;
        ensure!(bytes.len() as u64 <= MAX_HEADER, "Oversize torch metadata");
        bytes
    };
    if zip.index_for_name(&format!("{prefix}/byteorder")).is_some() {
        let mut order = String::new();
        zip.by_name(&format!("{prefix}/byteorder"))?
            .take(16)
            .read_to_string(&mut order)?;
        ensure!(
            order == "little",
            "Only little endian tensors are supported"
        );
    }
    let mut result = BTreeMap::new();
    for (name, view) in parse(&bytes)? {
        let storage = view.storage;
        let entry = zip.by_name(&format!("{prefix}/data/{}", storage.key))?;
        let unit = storage.dtype.size() as u64;
        ensure!(
            entry.compression() == CompressionMethod::Stored
                && !entry.encrypted()
                && entry.size() == entry.compressed_size()
                && storage.len.checked_mul(unit) == Some(entry.size())
                && entry
                    .data_start()
                    .checked_add(entry.size())
                    .is_some_and(|end| end <= file_size),
            "Invalid torch storage for {name}"
        );
        result.insert(
            name.to_owned(),
            Tensor {
                path: path.to_owned(),
                offset: entry.data_start() + view.offset * unit,
                shape: view.shape,
                dtype: storage.dtype,
            },
        );
    }
    Ok(result)
}

#[derive(Clone, Copy)]
struct Storage<'a> {
    key: &'a str,
    dtype: Dtype,
    len: u64,
}

#[derive(Clone)]
struct View<'a> {
    storage: Storage<'a>,
    offset: u64,
    shape: Vec<usize>,
}

#[derive(Clone)]
enum Value<'a> {
    Mark,
    Literal,
    Int(u64),
    Text(&'a str),
    Tuple(Rc<[Value<'a>]>),
    Dict(usize),
    OrderedDict,
    Rebuild(bool),
    StorageType(Dtype),
    StorageRef(Storage<'a>),
    TensorView(View<'a>),
}

use Value::*;

impl<'a> Value<'a> {
    fn int(&self) -> Result<u64> {
        if let Int(v) = self {
            Ok(*v)
        } else {
            bail!("Expected a nonnegative integer")
        }
    }
    fn text(&self) -> Result<&'a str> {
        if let Text(s) = self {
            Ok(s)
        } else {
            bail!("Expected a string")
        }
    }
    fn tuple(&self) -> Result<&[Self]> {
        if let Tuple(t) = self {
            Ok(t)
        } else {
            bail!("Expected a tuple")
        }
    }
    fn dict(&self) -> Result<usize> {
        if let Dict(id) = self {
            Ok(*id)
        } else {
            bail!("Expected a dictionary")
        }
    }
    fn global(module: &str, symbol: &str) -> Result<Self> {
        Ok(match (module, symbol) {
            ("collections", "OrderedDict") => OrderedDict,
            ("torch._utils", "_rebuild_tensor") => Rebuild(false),
            ("torch._utils", "_rebuild_tensor_v2") => Rebuild(true),
            ("torch", "FloatStorage") => StorageType(Dtype::F32),
            ("torch", "HalfStorage") => StorageType(Dtype::F16),
            ("torch", "BFloat16Storage") => StorageType(Dtype::BF16),
            _ => bail!("Unsupported pickle global {module}.{symbol}"),
        })
    }
    fn persistent(&self) -> Result<Self> {
        let [Text("storage"), StorageType(dtype), Text(key), Text(_device), Int(len)] =
            self.tuple()?
        else {
            bail!("Expected a typed torch storage");
        };
        ensure!(
            !key.is_empty() && key.len() <= 20 && key.bytes().all(|b| b.is_ascii_digit()),
            "Invalid storage key"
        );
        Ok(StorageRef(Storage {
            key,
            dtype: *dtype,
            len: *len,
        }))
    }
    fn rebuild(&self, v2: bool) -> Result<Self> {
        let [StorageRef(storage), Int(offset), Tuple(dims), Tuple(strides), tail @ ..] =
            self.tuple()?
        else {
            bail!("Invalid torch tensor arguments");
        };
        ensure!(
            if v2 {
                matches!(tail, [Literal, Dict(_) | Literal])
            } else {
                tail.is_empty()
            },
            "Unsupported tensor metadata"
        );
        ensure!(
            dims.len() == strides.len() && dims.len() <= MAX_RANK,
            "Invalid tensor rank"
        );
        let shape = dims
            .iter()
            .map(|d| Ok(usize::try_from(d.int()?)?))
            .collect::<Result<Vec<_>>>()?;
        let count = elements(&shape)? as u64;
        ensure!(
            offset
                .checked_add(count)
                .is_some_and(|end| end <= storage.len),
            "Tensor extends beyond storage"
        );
        let mut stride = 1;
        for (d, s) in shape.iter().zip(strides.iter()).rev() {
            ensure!(*d == 1 || stride == s.int()?, "Non-contiguous torch tensor");
            stride *= *d as u64;
        }
        Ok(TensorView(View {
            storage: *storage,
            offset: *offset,
            shape,
        }))
    }
}

fn take<'a>(data: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
    ensure!(n <= data.len(), "Truncated pickle");
    let (bytes, rest) = data.split_at(n);
    *data = rest;
    Ok(bytes)
}

fn uint(data: &mut &[u8], n: usize) -> Result<u64> {
    ensure!(n <= 8, "Oversize pickle integer");
    let mut bytes = [0u8; 8];
    bytes[..n].copy_from_slice(take(data, n)?);
    Ok(u64::from_le_bytes(bytes))
}

fn line<'a>(data: &mut &'a [u8]) -> Result<&'a str> {
    let n = data
        .iter()
        .position(|b| *b == b'\n')
        .context("Missing pickle newline")?;
    ensure!(n <= 128, "Oversize pickle symbol");
    Ok(str::from_utf8(&take(data, n + 1)?[..n])?)
}

fn marked<'a>(stack: &mut Vec<Value<'a>>) -> Result<Vec<Value<'a>>> {
    let index = stack
        .iter()
        .rposition(|v| matches!(v, Mark))
        .context("Missing pickle mark")?;
    let items = stack.split_off(index + 1);
    stack.pop();
    Ok(items)
}

fn parse(mut data: &[u8]) -> Result<BTreeMap<&str, View<'_>>> {
    ensure!(
        matches!(take(&mut data, 2)?, [0x80, 2..=5]),
        "Expected a protocol 2-5 pickle"
    );
    let mut stack = Vec::<Value>::new();
    let mut memo = HashMap::<u64, Value>::new();
    let mut dicts = Vec::<BTreeMap<&str, Value>>::new();
    let mut pairs = 0;
    macro_rules! pop {
        () => {
            stack.pop().context("Empty pickle stack")?
        };
    }
    loop {
        ensure!(
            stack.len() < MAX_TENSORS * 2 + 64
                && dicts.len() < MAX_TENSORS * 3
                && memo.len() < MAX_TENSORS * 16,
            "Excessive pickle complexity"
        );
        let op = take(&mut data, 1)?[0];
        let value = match op {
            b'(' => Mark,
            b'N' | 0x88 | 0x89 => Literal,
            0x95 => {
                let size = uint(&mut data, 8)?;
                ensure!(size <= data.len() as u64, "Truncated pickle frame");
                continue;
            }
            b'K' => Int(uint(&mut data, 1)?),
            b'M' => Int(uint(&mut data, 2)?),
            b'J' => {
                let n = uint(&mut data, 4)?;
                ensure!(n <= i32::MAX as u64, "Negative pickle integer");
                Int(n)
            }
            0x8a => {
                let n = uint(&mut data, 1)? as usize;
                ensure!(
                    n == 0 || data.get(n - 1).is_some_and(|b| *b < 128),
                    "Negative pickle integer"
                );
                Int(uint(&mut data, n)?)
            }
            b'X' | 0x8c => {
                let n = uint(&mut data, if op == b'X' { 4 } else { 1 })? as usize;
                ensure!(n <= 1024, "Oversize pickle string");
                Text(str::from_utf8(take(&mut data, n)?)?)
            }
            b'c' => Value::global(line(&mut data)?, line(&mut data)?)?,
            0x93 => {
                let symbol = pop!().text()?;
                Value::global(pop!().text()?, symbol)?
            }
            b'q' | b'r' | 0x94 => {
                let index = if op == 0x94 {
                    memo.len() as u64
                } else {
                    uint(&mut data, if op == b'q' { 1 } else { 4 })?
                };
                let top = stack.last().context("Empty pickle memo entry")?;
                ensure!(
                    !matches!(top, Mark) && memo.insert(index, top.clone()).is_none(),
                    "Invalid pickle memo entry"
                );
                continue;
            }
            b'h' | b'j' => {
                let index = uint(&mut data, if op == b'h' { 1 } else { 4 })?;
                memo.get(&index)
                    .context("Missing pickle memo entry")?
                    .clone()
            }
            b')' | b't' | 0x85..=0x87 => {
                let values = if op == b't' {
                    marked(&mut stack)?
                } else {
                    let n = if op == b')' { 0 } else { (op - 0x84) as usize };
                    ensure!(stack.len() >= n, "Truncated pickle tuple");
                    stack.split_off(stack.len() - n)
                };
                // Only tensor arguments may contain nested tuples (shape and stride).
                ensure!(
                    values.len() <= MAX_RANK
                        && values.iter().all(|v| match v {
                            Tuple(members) => members.iter().all(|m| matches!(m, Int(_))),
                            Mark => false,
                            _ => true,
                        }),
                    "Invalid pickle tuple"
                );
                Tuple(values.into())
            }
            b'Q' => pop!().persistent()?,
            b'}' | b'R' => {
                if op == b'R' {
                    let args = pop!();
                    match pop!() {
                        OrderedDict if args.tuple()?.is_empty() => (),
                        Rebuild(v2) => {
                            stack.push(args.rebuild(v2)?);
                            continue;
                        }
                        _ => bail!("Unsupported pickle reduction"),
                    }
                }
                dicts.push(BTreeMap::new());
                Dict(dicts.len() - 1)
            }
            b's' | b'u' => {
                let entries = if op == b'u' {
                    marked(&mut stack)?
                } else {
                    ensure!(stack.len() >= 3, "Truncated pickle dictionary");
                    stack.split_off(stack.len() - 2)
                };
                let id = stack.last().context("Missing dictionary")?.dict()?;
                pairs += entries.len() / 2;
                ensure!(
                    pairs <= MAX_TENSORS * 4 && entries.len() % 2 == 0,
                    "Invalid dictionary size"
                );
                let mut entries = entries.into_iter();
                while let Some(key) = entries.next() {
                    ensure!(
                        dicts[id]
                            .insert(
                                key.text()?,
                                entries.next().context("Missing dictionary value")?
                            )
                            .is_none(),
                        "Duplicate state dictionary key"
                    );
                }
                continue;
            }
            b'b' => {
                // OrderedDict state_dict._metadata is separate from the tensors.
                let attrs = pop!().dict()?;
                ensure!(
                    dicts[attrs].len() == 1
                        && matches!(dicts[attrs].get("_metadata"), Some(Dict(_))),
                    "Unsupported pickle object state"
                );
                stack.last().context("Missing state dictionary")?.dict()?;
                continue;
            }
            b'.' => {
                ensure!(
                    stack.len() == 1 && data.is_empty(),
                    "Invalid pickle termination"
                );
                let id = pop!().dict()?;
                ensure!(dicts[id].len() <= MAX_TENSORS, "Too many tensors");
                let mut tensors = BTreeMap::new();
                for (name, value) in std::mem::take(&mut dicts[id]) {
                    let TensorView(view) = value else {
                        bail!("Expected a tensor for {name}")
                    };
                    ensure!(!name.is_empty(), "Empty tensor name");
                    tensors.insert(name, view);
                }
                return Ok(tensors);
            }
            _ => bail!("Unsupported pickle opcode {op:#x}"),
        };
        stack.push(value);
    }
}
