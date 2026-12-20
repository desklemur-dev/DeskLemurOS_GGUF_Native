// SPDX-License-Identifier: MIT
// Copyright (c) 2026 desklemur-dev

//! GGUF v3, little-endian. Keep only a bounded chunk of one tensor in memory.
use crate::{
    model::{Plan, Transform, Weight},
    source::{Dtype, Tensor},
    Value,
};
use anyhow::{ensure, Context, Result};
use half::{bf16, f16};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufWriter, Read, Seek, SeekFrom, Write},
};

fn word(w: &mut impl Write, n: u32) -> Result<()> {
    Ok(w.write_all(&n.to_le_bytes())?)
}
fn count(w: &mut impl Write, n: usize) -> Result<()> {
    Ok(w.write_all(&(n as u64).to_le_bytes())?)
}
fn string(w: &mut impl Write, s: &str) -> Result<()> {
    count(w, s.len())?;
    Ok(w.write_all(s.as_bytes())?)
}
fn array(w: &mut impl Write, kind: u32, n: usize) -> Result<()> {
    word(w, 9)?;
    word(w, kind)?;
    count(w, n)
}
fn field(w: &mut impl Write, v: &Value) -> Result<()> {
    match v {
        Value::U32(x) => {
            word(w, 4)?;
            word(w, *x)?;
        }
        Value::F32(x) => {
            word(w, 6)?;
            word(w, x.to_bits())?;
        }
        Value::Bool(x) => {
            word(w, 7)?;
            w.write_all(&[*x as u8])?;
        }
        Value::Str(x) => {
            word(w, 8)?;
            string(w, x)?;
        }
        Value::Strings(xs) => {
            array(w, 8, xs.len())?;
            for x in xs {
                string(w, x)?;
            }
        }
        Value::Bools(xs) => {
            array(w, 7, xs.len())?;
            for &x in xs {
                w.write_all(&[x as u8])?;
            }
        }
        Value::U32s(xs) => {
            array(w, 4, xs.len())?;
            for &x in xs {
                word(w, x)?;
            }
        }
        Value::Ints(xs) => {
            array(w, 5, xs.len())?;
            for x in xs {
                word(w, *x as u32)?;
            }
        }
        Value::Floats(xs) => {
            array(w, 6, xs.len())?;
            for x in xs {
                word(w, x.to_bits())?;
            }
        }
    }
    Ok(())
}

fn pad(bytes: u64) -> usize {
    ((32 - bytes % 32) % 32) as usize
}

fn descriptor(
    w: &mut impl Write,
    offset: &mut u64,
    name: &str,
    dims: &[usize],
    q8: bool,
) -> Result<usize> {
    string(w, name)?;
    word(w, dims.len() as u32)?;
    for &dim in dims.iter().rev() {
        count(w, dim)?;
    }
    word(w, if q8 { 8 } else { 0 })?;
    w.write_all(&offset.to_le_bytes())?;
    let elements = dims
        .iter()
        .try_fold(1u64, |x, &n| x.checked_mul(n as u64))
        .context("Invalid shape")?;
    let bytes = if q8 {
        (elements / 32).checked_mul(34)
    } else {
        elements.checked_mul(4)
    }
    .context("Output tensor size overflow")?;
    let padding = pad(bytes);
    *offset = offset
        .checked_add(bytes)
        .and_then(|n| n.checked_add(padding as u64))
        .context("Output size overflow")?;
    Ok(padding)
}

pub(crate) fn decode(raw: &[u8], dtype: Dtype) -> f32 {
    match dtype {
        Dtype::BF16 => bf16::from_le_bytes([raw[0], raw[1]]).to_f32(),
        Dtype::F16 => f16::from_le_bytes([raw[0], raw[1]]).to_f32(),
        Dtype::F32 => f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
    }
}
fn encode(w: &mut impl Write, data: &[u8], dtype: Dtype, q8: bool) -> Result<()> {
    encode_scaled(w, data, dtype, q8, 1.)
}

fn encode_scaled(
    w: &mut impl Write,
    data: &[u8],
    dtype: Dtype,
    q8: bool,
    scale: f32,
) -> Result<()> {
    let width = dtype.size();
    let value = |raw: &[u8]| decode(raw, dtype) * scale;
    if !q8 {
        for raw in data.chunks_exact(width) {
            let x = value(raw);
            ensure!(x.is_finite(), "Non-finite weight");
            w.write_all(&x.to_le_bytes())?;
        }
        return Ok(());
    }
    ensure!(
        data.len().is_multiple_of(32 * width),
        "Incomplete Q8_0 block"
    );
    for block in data.chunks_exact(32 * width) {
        let mut values = [0f32; 32];
        let mut max = 0f32;
        for (x, raw) in values.iter_mut().zip(block.chunks_exact(width)) {
            *x = value(raw);
            ensure!(x.is_finite(), "Non-finite weight");
            max = max.max(x.abs());
        }
        let d = max / 127.;
        let scale = f16::from_f32(d);
        ensure!(scale.is_finite(), "Q8_0 scale overflow");
        let inv = if d > 0. { 1. / d } else { 0. };
        let mut encoded = [0u8; 34];
        encoded[..2].copy_from_slice(&scale.to_le_bytes());
        if scale != f16::ZERO {
            for (byte, x) in encoded[2..].iter_mut().zip(values) {
                *byte = (x * inv).round() as i8 as u8;
            }
        }
        w.write_all(&encoded)?;
    }
    Ok(())
}

fn stream(
    w: &mut impl Write,
    t: &Tensor,
    heads: Option<usize>,
    q8: bool,
    buffer: &mut [u8],
) -> Result<()> {
    let mut f = File::open(&t.path)?;
    f.seek(SeekFrom::Start(t.offset))?;
    let bytes = t
        .shape
        .iter()
        .try_fold(t.dtype.size(), |x, n| x.checked_mul(*n))
        .context("Input size overflow")?;
    if let Some(heads) = heads {
        // Turn split half-heads into adjacent rotary pairs. Read a contiguous
        // strip from each half, then interleave without allocating a full head.
        let rows = t.shape[0];
        ensure!(
            heads > 0 && rows.is_multiple_of(heads) && (rows / heads).is_multiple_of(2),
            "Invalid rotary shape"
        );
        let half = rows / heads / 2;
        let stride = bytes / rows;
        let (left, right) = buffer.split_at_mut(buffer.len() / 2);
        ensure!(
            stride > 0 && stride <= left.len(),
            "Unsupported rotary row size"
        );
        for head in 0..heads {
            let first = head * 2 * half;
            for start in (0..half).step_by(left.len() / stride) {
                let n = (half - start).min(left.len() / stride) * stride;
                f.seek(SeekFrom::Start(
                    t.offset + ((first + start) * stride) as u64,
                ))?;
                f.read_exact(&mut left[..n])?;
                f.seek(SeekFrom::Start(
                    t.offset + ((first + half + start) * stride) as u64,
                ))?;
                f.read_exact(&mut right[..n])?;
                for (a, b) in left[..n]
                    .chunks_exact(stride)
                    .zip(right[..n].chunks_exact(stride))
                {
                    encode(w, a, t.dtype, q8)?;
                    encode(w, b, t.dtype, q8)?;
                }
            }
        }
    } else {
        let mut remaining = bytes;
        while remaining > 0 {
            let n = remaining.min(buffer.len());
            f.read_exact(&mut buffer[..n])?;
            encode(w, &buffer[..n], t.dtype, q8)?;
            remaining -= n;
        }
    }
    Ok(())
}

// Validate derived dimensions before emitting offsets. The source inventory
// already bounds the element count and byte extent of each input.
fn dimensions(
    weight: &Weight,
    t: &Tensor,
    inputs: &BTreeMap<String, Tensor>,
) -> Result<Vec<usize>> {
    let mut dims = t.shape.clone();
    if !matches!(
        weight.transform,
        Transform::Identity | Transform::F32 | Transform::SliceRows(..)
    ) {
        ensure!(
            weight.permute_heads.is_none(),
            "Conflicting tensor transforms"
        );
    }
    match &weight.transform {
        Transform::Identity | Transform::F32 => (),
        Transform::Scale(factor) => ensure!(factor.is_finite(), "Invalid scale"),
        Transform::ScaleRows(parts) => {
            ensure!(
                dims.len() == 2
                    && parts.iter().all(|(n, x)| *n > 0 && x.is_finite())
                    && parts
                        .iter()
                        .try_fold(0usize, |acc, (n, _)| acc.checked_add(*n))
                        == Some(dims[0]),
                "Invalid row scaling groups"
            );
        }
        Transform::NegExp => {
            ensure!(matches!(dims.len(), 1 | 2), "Invalid state matrix");
            if dims.len() == 1 {
                dims.push(1);
            }
        }
        Transform::ReshapeF32(shape) => {
            ensure!(
                (1..=4).contains(&shape.len())
                    && !shape.contains(&0)
                    && shape.iter().try_fold(1usize, |acc, &n| acc.checked_mul(n))
                        == Some(t.shape.iter().product::<usize>()),
                "Invalid state reshape"
            );
            dims.clone_from(shape);
        }
        Transform::Transpose => {
            ensure!(dims.len() == 2, "Expected a matrix for transpose");
            dims.swap(0, 1);
        }
        Transform::ExpertRows { experts, transpose } => {
            ensure!(
                dims.len() == 2
                    && *experts > 0
                    && dims[0] >= *experts
                    && dims[0].is_multiple_of(*experts),
                "Invalid flattened expert matrix"
            );
            dims = vec![*experts, dims[0] / experts, dims[1]];
            if *transpose {
                dims.swap(1, 2);
            }
        }
        Transform::Mla {
            heads,
            nope,
            value,
            key,
        } => {
            ensure!(
                dims.len() == 2
                    && *heads > 0
                    && *nope > 0
                    && *value > 0
                    && nope
                        .checked_add(*value)
                        .and_then(|width| width.checked_mul(*heads))
                        == Some(dims[0]),
                "Invalid packed MLA projection"
            );
            let rank = dims[1];
            dims = if *key {
                vec![*heads, rank, *nope]
            } else {
                vec![*heads, *value, rank]
            };
        }
        Transform::SliceRows(start, len) => {
            ensure!(
                dims.len() == 2 && *len > 0 && *start < dims[0] && *len <= dims[0] - start,
                "Invalid projection bounds"
            );
            dims[0] = *len;
        }
        Transform::Rows(order)
        | Transform::SelectRows(order)
        | Transform::StateLog(order)
        | Transform::Columns(order) => {
            let axis = usize::from(matches!(weight.transform, Transform::Columns(_)));
            let select = matches!(weight.transform, Transform::SelectRows(_));
            if matches!(weight.transform, Transform::Rows(_)) && dims.len() == 3 && dims[1] == 1 {
                // Depthwise convolution filters come from HF as [channels, 1, kernel].
                dims.remove(1);
            }
            ensure!(
                match weight.transform {
                    Transform::StateLog(_) => dims.len() == 1,
                    Transform::Rows(_) => matches!(dims.len(), 1 | 2),
                    _ => dims.len() == 2,
                },
                "Invalid indexed tensor"
            );
            ensure!(
                !order.is_empty()
                    && (order.len() == dims[axis] || select && order.len() < dims[axis]),
                "Invalid index count"
            );
            let mut seen = vec![false; dims[axis]];
            for &src in order {
                ensure!(
                    src < seen.len() && !std::mem::replace(&mut seen[src], true),
                    "Invalid index permutation"
                );
            }
            dims[axis] = order.len();
        }
        Transform::Squeeze => {
            ensure!(dims.len() == 2 && dims[0] == 1, "Expected singleton row");
            dims.remove(0);
        }
        Transform::Add(offset) => ensure!(
            offset.is_finite() && dims.len() == 1,
            "Expected a normalization vector"
        ),
        Transform::Stack(names) => {
            ensure!(
                matches!(dims.len(), 1 | 2) && names.first() == Some(&weight.src),
                "Invalid expert stack"
            );
            for name in names {
                ensure!(
                    inputs.get(name).is_some_and(|part| part.shape == dims),
                    "Missing or inconsistent expert {name}"
                );
            }
            dims.insert(0, names.len());
        }
        Transform::ExpertHalf(which) => {
            ensure!(
                *which < 2 && matches!(dims.len(), 2 | 3),
                "Invalid expert split"
            );
            let axis = dims.len() - 2;
            ensure!(
                dims[axis].is_multiple_of(2),
                "Packed gate/up must have even height"
            );
            dims[axis] /= 2;
        }
    }
    Ok(dims)
}

fn transformed(
    w: &mut impl Write,
    weight: &Weight,
    t: &Tensor,
    inputs: &BTreeMap<String, Tensor>,
    q8: bool,
    buf: &mut [u8],
) -> Result<()> {
    let width = t.dtype.size();
    match &weight.transform {
        Transform::Identity | Transform::F32 | Transform::Squeeze | Transform::ReshapeF32(_) => {
            stream(w, t, weight.permute_heads, q8, buf)
        }
        Transform::Stack(names) => {
            for name in names {
                stream(w, &inputs[name], None, q8, buf)?;
            }
            Ok(())
        }
        Transform::ExpertHalf(which) => {
            let mut part = t.clone();
            let axis = t.shape.len() - 2;
            let count = if axis == 0 { 1 } else { t.shape[0] };
            part.shape = vec![t.shape[axis] / 2, t.shape[axis + 1]];
            let bytes = part.shape[0] * part.shape[1] * width;
            for i in 0..count {
                part.offset = t.offset + ((2 * i + which) * bytes) as u64;
                stream(w, &part, None, q8, buf)?;
            }
            Ok(())
        }
        Transform::Scale(_) | Transform::ScaleRows(_) => {
            let mut file = File::open(&t.path)?;
            file.seek(SeekFrom::Start(t.offset))?;
            let single;
            let parts = match &weight.transform {
                Transform::Scale(factor) => {
                    single = [(t.shape[0], *factor)];
                    single.as_slice()
                }
                Transform::ScaleRows(rows) => rows.as_slice(),
                _ => unreachable!(),
            };
            let stride = t.shape[1..].iter().product::<usize>() * width;
            for &(rows, factor) in parts {
                let mut left = rows * stride;
                while left > 0 {
                    let count = left.min(buf.len());
                    file.read_exact(&mut buf[..count])?;
                    encode_scaled(w, &buf[..count], t.dtype, q8, factor)?;
                    left -= count;
                }
            }
            Ok(())
        }
        Transform::Add(_) | Transform::NegExp => {
            let mut file = File::open(&t.path)?;
            file.seek(SeekFrom::Start(t.offset))?;
            let mut n = t.shape.iter().product::<usize>() * width;
            while n > 0 {
                let len = n.min(buf.len());
                let chunk = &mut buf[..len];
                file.read_exact(chunk)?;
                for raw in chunk.chunks_exact(width) {
                    let x = decode(raw, t.dtype);
                    ensure!(x.is_finite(), "Non-finite input");
                    let value = if let Transform::Add(offset) = weight.transform {
                        x + offset
                    } else {
                        -x.exp()
                    };
                    ensure!(value.is_finite(), "Invalid transformed value");
                    w.write_all(&value.to_le_bytes())?;
                }
                n -= chunk.len();
            }
            Ok(())
        }
        Transform::SliceRows(start, len) => {
            let mut part = t.clone();
            part.offset += (start * width * t.shape[1]) as u64;
            part.shape[0] = *len;
            stream(w, &part, weight.permute_heads, q8, buf)
        }
        Transform::Rows(rows) | Transform::SelectRows(rows) | Transform::StateLog(rows) => {
            let mut file = File::open(&t.path)?;
            let stride = width * t.shape[1..].iter().product::<usize>();
            ensure!(stride <= buf.len(), "Unsupported row size");
            // Coalesce contiguous rows, e.g. all values belonging to one head.
            let mut i = 0;
            while i < rows.len() {
                let first = rows[i];
                let mut count = 1;
                while count < buf.len() / stride && rows.get(i + count) == Some(&(first + count)) {
                    count += 1;
                }
                let block = &mut buf[..count * stride];
                file.seek(SeekFrom::Start(t.offset + (first * stride) as u64))?;
                file.read_exact(block)?;
                if matches!(weight.transform, Transform::StateLog(_)) {
                    for raw in block.chunks_exact(width) {
                        let x = decode(raw, t.dtype);
                        let value = -x.exp();
                        ensure!(
                            x.is_finite() && value.is_finite(),
                            "Invalid state coefficient"
                        );
                        w.write_all(&value.to_le_bytes())?;
                    }
                } else {
                    encode(w, block, t.dtype, q8)?;
                }
                i += count;
            }
            Ok(())
        }
        Transform::Columns(cols) => {
            let mut file = File::open(&t.path)?;
            file.seek(SeekFrom::Start(t.offset))?;
            let stride = width * cols.len();
            ensure!(stride <= buf.len() / 2, "Unsupported row size");
            let (input, output) = buf[..stride * 2].split_at_mut(stride);
            for _ in 0..t.shape[0] {
                file.read_exact(input)?;
                for (chunk, &col) in output.chunks_exact_mut(width).zip(cols) {
                    chunk.copy_from_slice(&input[col * width..(col + 1) * width]);
                }
                encode(w, output, t.dtype, q8)?;
            }
            Ok(())
        }
        Transform::Transpose => transpose(w, t, q8, buf),
        Transform::ExpertRows {
            experts,
            transpose: flip,
        } => {
            if !flip {
                return stream(w, t, None, q8, buf);
            }
            let mut part = t.clone();
            part.shape[0] /= experts;
            let stride = part.shape[0] * part.shape[1] * width;
            for i in 0..*experts {
                part.offset = t.offset + (i * stride) as u64;
                transpose(w, &part, q8, buf)?;
            }
            Ok(())
        }
        Transform::Mla {
            heads,
            nope,
            value,
            key,
        } => {
            // One [K; V] block per attention head. Only K changes axis order.
            let mut part = t.clone();
            part.shape[0] = if *key { *nope } else { *value };
            let stride = t.shape[1] * width;
            for i in 0..*heads {
                let first = i * (nope + value) + if *key { 0 } else { *nope };
                part.offset = t.offset + (first * stride) as u64;
                if *key {
                    transpose(w, &part, q8, buf)?;
                } else {
                    stream(w, &part, None, q8, buf)?;
                }
            }
            Ok(())
        }
    }
}

fn transpose(w: &mut impl Write, t: &Tensor, q8: bool, buf: &mut [u8]) -> Result<()> {
    let width = t.dtype.size();
    // Read column tiles so even a large Conv1D matrix is never materialized.
    let (rows, cols) = (t.shape[0], t.shape[1]);
    let mut file = File::open(&t.path)?;
    let stride = width * rows;
    let tile = cols.min((16 << 20) / stride).min(buf.len() / width);
    ensure!(tile > 0, "Unsupported transpose width");
    let mut out = vec![0; tile * stride];
    for start in (0..cols).step_by(tile) {
        let n = (cols - start).min(tile);
        for row in 0..rows {
            file.seek(SeekFrom::Start(
                t.offset + ((row * cols + start) * width) as u64,
            ))?;
            file.read_exact(&mut buf[..n * width])?;
            for (col, raw) in buf[..n * width].chunks_exact(width).enumerate() {
                let pos = col * stride + row * width;
                out[pos..pos + width].copy_from_slice(raw);
            }
        }
        encode(w, &out[..n * stride], t.dtype, q8)?;
    }
    Ok(())
}

pub fn write(file: &mut File, plan: &Plan, tensors: &BTreeMap<String, Tensor>) -> Result<()> {
    let mut extra = Vec::new();
    if let Some(v) = &plan.rope_freqs {
        extra.push(("rope_freqs.weight", v));
    }
    if let Some([long, short]) = &plan.longrope {
        extra.push(("rope_factors_long.weight", long));
        extra.push(("rope_factors_short.weight", short));
    }
    let mut w = BufWriter::with_capacity(1 << 20, file);
    w.write_all(b"GGUF")?;
    word(&mut w, 3)?;
    count(&mut w, plan.tensors.len() + extra.len())?;
    count(&mut w, plan.metadata.len())?;
    for (k, v) in &plan.metadata {
        string(&mut w, k)?;
        field(&mut w, v)?;
    }
    let mut offset = 0;
    let mut layout = Vec::new();
    let mut names = std::collections::BTreeSet::new();
    for weight in &plan.tensors {
        ensure!(
            names.insert(weight.dst.as_str()) && !extra.iter().any(|(n, _)| weight.dst == *n),
            "Duplicate output {}",
            weight.dst
        );
        let t = tensors.get(&weight.src).context("Missing planned weight")?;
        let dims = dimensions(weight, t, tensors)?;
        let q8 = !(t.shape.len() == 1 && matches!(weight.transform, Transform::Stack(_)))
            && !matches!(
                weight.transform,
                Transform::F32 | Transform::ReshapeF32(_) | Transform::NegExp
            )
            && dims.len() >= 2
            && dims.last().is_some_and(|n| n % 32 == 0);
        let padding = descriptor(&mut w, &mut offset, &weight.dst, &dims, q8)?;
        layout.push((weight, t, q8, padding, offset));
    }
    ensure!(
        layout.iter().any(|item| item.2),
        "No matrix supports Q8_0 blocks"
    );
    let mut constants = Vec::new();
    for (name, values) in extra {
        let pad = descriptor(&mut w, &mut offset, name, &[values.len()], false)?;
        constants.push((values, pad));
    }
    let pos = w.stream_position()?;
    w.write_all(&[0; 32][..pad(pos)])?;
    let mut buffer = vec![0; 2 << 20];
    let mut previous = 0;
    for (weight, t, q8, padding, end) in layout {
        transformed(&mut w, weight, t, tensors, q8, &mut buffer)
            .with_context(|| format!("Converting {}", weight.src))?;
        w.write_all(&[0; 32][..padding])?;
        let percent = end as u128 * 100 / offset as u128;
        if percent > previous {
            println!("Writing: {percent}%");
            previous = percent;
        }
    }
    for (freqs, last_pad) in constants {
        for x in freqs {
            w.write_all(&x.to_le_bytes())?;
        }
        w.write_all(&[0; 32][..last_pad])?;
    }
    w.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn zero_signed_and_invalid_blocks() {
        let mut out = Vec::new();
        encode(&mut out, &[0; 64], Dtype::BF16, true).unwrap();
        assert_eq!(out, [0u8; 34]);
        let mut block = vec![0; 128];
        block[..4].copy_from_slice(&(-127f32).to_le_bytes());
        block[4..8].copy_from_slice(&1.5f32.to_le_bytes());
        encode(&mut out, &block, Dtype::F32, true).unwrap();
        assert_eq!(&out[34..38], &[0, 60, 129, 2]);
        block[..4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(encode(&mut out, &block, Dtype::F32, true).is_err());
    }
    #[test]
    fn streamed_transforms_preserve_layout_and_offsets() -> Result<()> {
        let path =
            std::env::temp_dir().join(format!("desklemur-write-{}.test", std::process::id()));
        let mut f = File::options().write(true).create_new(true).open(&path)?;
        for v in 0..=12 {
            f.write_all(&(v as f32).to_le_bytes())?;
        }
        drop(f);
        let run = |shape: &[usize], transform: Transform| -> Result<(Vec<usize>, Vec<f32>)> {
            let t = Tensor {
                path: path.clone(),
                offset: 4,
                shape: shape.to_vec(),
                dtype: Dtype::F32,
            };
            let mut second = t.clone();
            second.offset = 28;
            let inputs = BTreeMap::from([("first".into(), t.clone()), ("second".into(), second)]);
            let weight = Weight {
                src: "first".into(),
                dst: "result".into(),
                permute_heads: None,
                transform,
            };
            let dims = dimensions(&weight, &t, &inputs)?;
            let mut result = Vec::new();
            transformed(&mut result, &weight, &t, &inputs, false, &mut [0; 32])?;
            let values = result
                .as_chunks::<4>()
                .0
                .iter()
                .map(|v| f32::from_le_bytes(*v))
                .collect::<Vec<_>>();
            assert_eq!(dims.iter().product::<usize>(), values.len());
            Ok((dims, values))
        };
        assert_eq!(
            run(&[2, 3], Transform::Transpose)?,
            (vec![3, 2], vec![1., 4., 2., 5., 3., 6.])
        );
        assert_eq!(
            run(&[3, 2], Transform::Rows(vec![2, 0, 1]))?.1,
            [5., 6., 1., 2., 3., 4.]
        );
        assert_eq!(
            run(&[2, 2, 3], Transform::ExpertHalf(1))?.1,
            [4., 5., 6., 10., 11., 12.]
        );
        assert_eq!(
            run(&[4, 3], Transform::SliceRows(1, 2))?.1,
            [4., 5., 6., 7., 8., 9.]
        );
        assert_eq!(
            run(
                &[1, 3],
                Transform::Stack(vec!["first".into(), "second".into()])
            )?,
            (vec![2, 1, 3], vec![1., 2., 3., 7., 8., 9.])
        );
        assert_eq!(
            run(&[3, 2], Transform::ScaleRows(vec![(1, 0.5), (2, 2.)]))?.1,
            [0.5, 1., 6., 8., 10., 12.]
        );
        assert!(run(&[2, 2], Transform::ScaleRows(vec![(1, 0.5)])).is_err());
        let expert = |transpose| Transform::ExpertRows {
            experts: 2,
            transpose,
        };
        assert_eq!(
            run(&[4, 3], expert(true))?,
            (
                vec![2, 3, 2],
                vec![1., 4., 2., 5., 3., 6., 7., 10., 8., 11., 9., 12.]
            )
        );
        assert_eq!(run(&[4, 3], expert(false))?.0, vec![2, 2, 3]);
        assert!(run(&[3, 2], expert(false)).is_err());
        let mla = |key| Transform::Mla {
            heads: 2,
            nope: 2,
            value: 1,
            key,
        };
        assert_eq!(
            run(&[6, 2], mla(true))?,
            (vec![2, 2, 2], vec![1., 3., 2., 4., 7., 9., 8., 10.])
        );
        assert_eq!(
            run(&[6, 2], mla(false))?,
            (vec![2, 1, 2], vec![5., 6., 11., 12.])
        );
        assert!(run(&[5, 2], mla(true)).is_err());
        assert_eq!(run(&[3], Transform::Scale(0.5))?.1, [0.5, 1., 1.5]);
        assert_eq!(run(&[3], Transform::Add(1.))?.1, [2., 3., 4.]);
        assert_eq!(run(&[1], Transform::NegExp)?.1, [-1f32.exp()]);
        assert!(run(&[2, 2], Transform::ReshapeF32(vec![3])).is_err());
        assert!(run(&[2, 2], Transform::Rows(vec![1, 1])).is_err());
        assert_eq!(
            run(&[3, 1, 2], Transform::Rows(vec![2, 0, 1]))?,
            (vec![3, 2], vec![5., 6., 1., 2., 3., 4.])
        );
        assert_eq!(
            run(&[3, 2], Transform::SelectRows(vec![2, 0]))?,
            (vec![2, 2], vec![5., 6., 1., 2.])
        );
        assert_eq!(
            run(&[2, 3], Transform::Columns(vec![1, 2, 0]))?.1,
            [2., 3., 1., 5., 6., 4.]
        );
        assert_eq!(
            run(&[3], Transform::StateLog(vec![1, 2, 0]))?.1,
            [-2f32.exp(), -3f32.exp(), -1f32.exp()]
        );
        assert!(run(&[2, 2], Transform::Columns(vec![1, 1])).is_err());
        assert!(run(&[2, 2], Transform::SelectRows(vec![2])).is_err());
        assert!(run(&[2, 2], Transform::SliceRows(1, 2)).is_err());
        std::fs::remove_file(path)?;
        Ok(())
    }
}
