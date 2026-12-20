// SPDX-License-Identifier: MIT
// Copyright (c) 2026 desklemur-dev

//! Vocabulary-only reader for BPE SentencePiece ModelProto files.
//! Parse the three known message levels, never recursively decode unknown data.
use anyhow::{bail, ensure, Context, Result};
use std::collections::HashSet;

const MAX_MODEL_BYTES: usize = 32 << 20;
const MAX_PIECES: usize = 1 << 20;
const MAX_PIECE_BYTES: usize = 4096;

struct Reader<'a>(&'a [u8]);

enum Field<'a> {
    Integer(u64),
    Bytes(&'a [u8]),
    Fixed32([u8; 4]),
    Fixed64,
}

impl<'a> Reader<'a> {
    fn take(&mut self, len: usize) -> Result<&'a [u8]> {
        ensure!(len <= self.0.len(), "Truncated SentencePiece field");
        let (bytes, rest) = self.0.split_at(len);
        self.0 = rest;
        Ok(bytes)
    }

    fn varint(&mut self) -> Result<u64> {
        let mut n = 0;
        for shift in (0..64).step_by(7) {
            let b = self.take(1)?[0];
            ensure!(shift < 63 || b <= 1, "SentencePiece varint overflow");
            n |= u64::from(b & 0x7f) << shift;
            if b < 0x80 {
                return Ok(n);
            }
        }
        bail!("Invalid SentencePiece varint")
    }

    fn next(&mut self) -> Result<Option<(u64, Field<'a>)>> {
        if self.0.is_empty() {
            return Ok(None);
        }
        let tag = self.varint()?;
        let id = tag >> 3;
        ensure!(
            (1..(1 << 29)).contains(&id),
            "Invalid SentencePiece field id"
        );
        let field = match tag & 7 {
            0 => Field::Integer(self.varint()?),
            1 => {
                self.take(8)?;
                Field::Fixed64
            }
            2 => {
                let len = usize::try_from(self.varint()?)?;
                Field::Bytes(self.take(len)?)
            }
            5 => Field::Fixed32(self.take(4)?.try_into()?),
            wire => bail!("Unsupported SentencePiece wire type {wire}"),
        };
        Ok(Some((id, field)))
    }
}

fn check_trainer(data: &[u8]) -> Result<()> {
    let mut trainer = Reader(data);
    let mut model_type = None;
    while let Some((id, value)) = trainer.next()? {
        match (id, value) {
            (3, Field::Integer(n)) if model_type.is_none() => model_type = Some(n),
            (3, _) => bail!("Invalid or duplicate SentencePiece model type"),
            _ => {}
        }
    }
    // An omitted TrainerSpec.model_type defaults to UNIGRAM (1).
    ensure!(model_type == Some(2), "Only SentencePiece BPE is supported");
    Ok(())
}

fn piece(data: &[u8]) -> Result<(&str, f32, i32)> {
    let mut reader = Reader(data);
    let (mut text, mut score, mut kind) = (None, None, None);
    while let Some((id, value)) = reader.next()? {
        match (id, value) {
            (1, Field::Bytes(bytes)) if text.is_none() => {
                ensure!(
                    (1..=MAX_PIECE_BYTES).contains(&bytes.len()),
                    "Invalid piece length"
                );
                text = Some(std::str::from_utf8(bytes)?);
            }
            (2, Field::Fixed32(b)) if score.is_none() => {
                let n = f32::from_le_bytes(b);
                ensure!(n.is_finite(), "Non-finite piece score");
                score = Some(n);
            }
            (3, Field::Integer(n)) if kind.is_none() => {
                // NORMAL, UNKNOWN, CONTROL, USER_DEFINED, UNUSED and BYTE
                // have identical numeric ids in SentencePiece and GGML.
                ensure!((1..=6).contains(&n), "Unknown piece type {n}");
                kind = Some(n as i32);
            }
            (1..=3, _) => bail!("Invalid or duplicate piece field {id}"),
            _ => {}
        }
    }
    Ok((
        text.context("Missing piece text")?,
        score.unwrap_or(0.0),
        kind.unwrap_or(1),
    ))
}

pub fn read(data: &[u8]) -> Result<Vec<(String, f32, i32)>> {
    ensure!(
        data.len() <= MAX_MODEL_BYTES,
        "SentencePiece model too large"
    );
    let mut model = Reader(data);
    let mut pieces = Vec::new();
    let mut seen = HashSet::new();
    let mut has_trainer = false;
    while let Some((id, value)) = model.next()? {
        match (id, value) {
            (1, Field::Bytes(bytes)) => {
                ensure!(pieces.len() < MAX_PIECES, "Too many SentencePiece tokens");
                let (text, score, kind) = piece(bytes)
                    .with_context(|| format!("Invalid SentencePiece token {}", pieces.len()))?;
                ensure!(seen.insert(text), "Duplicate SentencePiece token");
                pieces.push((text.to_owned(), score, kind));
            }
            (2, Field::Bytes(bytes)) if !has_trainer => {
                check_trainer(bytes)?;
                has_trainer = true;
            }
            (1 | 2, _) => bail!("Invalid SentencePiece ModelProto field {id}"),
            _ => {}
        }
    }
    ensure!(has_trainer, "Missing SentencePiece BPE trainer spec");
    ensure!(!pieces.is_empty(), "Empty SentencePiece vocabulary");
    Ok(pieces)
}

#[cfg(test)]
mod tests {
    use super::read;

    const BPE: &[u8] = b"\x12\x02\x18\x02";
    const TOKEN: &[u8] = b"\x0a\x03\x0a\x01x";

    #[test]
    fn preserves_vocab_order_defaults_and_scores() {
        let input = [
            &b"\x0a\x09\x0a\x05<unk>\x18\x02"[..],
            TOKEN,
            &b"\x0a\x0b\x0a\x04\xe2\x96\x81y\x15\x00\x00\x20\xc0"[..],
            &b"\x0a\x0a\x0a\x06<0x0A>\x18\x06"[..],
            BPE,
            &b"\x1a\x02\x10\x01"[..], // unrelated normalizer field
        ]
        .concat();
        assert_eq!(
            read(&input).unwrap(),
            vec![
                ("<unk>".to_owned(), 0.0, 2),
                ("x".to_owned(), 0.0, 1),
                ("▁y".to_owned(), -2.5, 1),
                ("<0x0A>".to_owned(), 0.0, 6),
            ]
        );
    }

    #[test]
    fn requires_explicit_bpe() {
        for spec in [
            &b""[..],
            b"\x12\x00",
            b"\x12\x02\x18\x01",
            b"\x12\x02\x18\x03",
        ] {
            assert!(read(&[TOKEN, spec].concat()).is_err());
        }
    }

    #[test]
    fn rejects_malformed_input() {
        for invalid in [
            &b"\x0a\x05\x0a\x01a\x18\x07"[..],        // invalid token type
            b"\x0a\x08\x0a\x01a\x15\x00\x00\x80\x7f", // infinity
            b"\x0a\x03\x0a\x01\xff",                  // invalid UTF-8
            b"\x0a\x03\x0a\x02a",                     // truncated string
            b"\x0a\xff\xff\xff\xff\xff\xff\xff\xff\xff\x02", // length overflow
            b"\x0a\x80",                              // incomplete varint
            b"\x08\x01",                              // wrong wire type
            b"\x00",                                  // zero field id
            TOKEN,                                    // duplicate text
            BPE,                                      // duplicate trainer
        ] {
            assert!(read(&[BPE, TOKEN, invalid].concat()).is_err());
        }
        assert!(read(BPE).is_err());
    }
}
