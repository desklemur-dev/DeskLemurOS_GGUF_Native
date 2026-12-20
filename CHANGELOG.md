# Changelog

## 0.3.1 · Unreleased

- Document the roles of desklemur-dev and OpenAI Codex in the
  [acknowledgments](README.md#acknowledgments).
- Use the application's pinned llama.cpp v1.2.0 for the
  [coverage table](README.md#llamacpp-coverage) and CPU validation.
- Add Beam, Bienenelfe1 (including Kolibri1), Domyn Edge, Flint,
  HRM-Text, LFM3 and Ricursive. Remove the EXAONE,
  EXAONE 4 and EXAONE MoE conversion paths, including both MoE class spellings.
  The registry now covers 111 classes, 97 model types and 89 GGUF IDs.
- Map byte-level tokenizer settings and turn delimiters for these layouts.
  Keep the Rust dependencies and license notices unchanged.

## 0.3.0

- Add 43 GGUF architecture IDs. The [coverage table](README.md#llamacpp-coverage)
  tracks 85 IDs across 92 model types and 107 Hugging Face class names.
- Add hybrid, latent attention, grouped and stacked expert, short convolution,
  variable head count and packed projection layouts.
- Handle selected LongRoPE variants, PLaMo 3 JSONL, DeepSeek and Falcon tokenizers.
- Validate synthetic conversions with a three-token CPU decode in llama.cpp 0.4.1.
- Keep the Rust dependencies and third-party notices unchanged.

## 0.2.0

- Expand the registry to 53 class names mapping to 42 GGUF architectures.
  Print the mappings as JSON with `--print-model-registry`.
- Add dense, mixture-of-experts, classic decoder, Gemma and Mamba layouts.
- Stream transposes, stacked experts, packed projections, shifted norms and state matrices.
- Check synthetic output layouts with a CPU-only build of llama.cpp 0.4.1.
- Preserve the existing dependency versions and include MIT and Unicode notices.

## 0.1.0 · Initial implementation

- Add a standalone Rust CLI for single and indexed Hugging Face checkpoints.
- Read F32, F16 and BF16 weights from safetensors and a data-only subset of
  PyTorch ZIP state dictionaries.
- Map dense Llama, Mistral, Qwen2 and Qwen3 text decoders to GGUF v3.
- Import BPE vocabularies, token IDs, chat templates and rotary metadata.
- Write Q8_0 blocks on the CPU and retain non-quantizable tensors in F32.
- Add synthetic reader, model layout, tokenizer and writer test cases.

Trained-model inference validation remains pending.
