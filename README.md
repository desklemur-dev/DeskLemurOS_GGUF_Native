# desklemur-gguf

A standalone Rust command-line converter for Hugging Face text models. It reads
local weights, maps tensors and tokenizer data, and writes a single **GGUF v3
Q8_0** file on the CPU. Conversion requires no Python interpreter, PyTorch,
GPU, model server, or DeskLemurOS installation.

**0.3.1 · Unreleased.** The [registry](#model-families) covers 111 Hugging Face
class names, 97 model types and 89 GGUF architecture identifiers.
See [llama.cpp coverage](#llamacpp-coverage) for the additions and remaining gaps.

## Quick start

Use a current stable Rust toolchain with Cargo and your platform's native linker.
The first build may download dependencies listed in [Cargo.lock](Cargo.lock).

```sh
cargo build --release --locked
cargo run --release --locked -- --print-supported-models
cargo run --release --locked -- --print-model-registry
cargo run --release --locked -- ./checkpoint --outfile ./model-Q8_0.gguf --model-name example
```

The executable is `target/release/desklemur-gguf` on macOS and Linux, or
`target\release\desklemur-gguf.exe` on Windows. Run it with `--help` for options.
The output directory must exist. Choose a new filename for each conversion.
The optional `--outtype` accepts `q8_0`, the default and only output format.

## Input directory

Use a complete local snapshot from one model revision. Include `config.json`,
one supported tokenizer, and one of these weight layouts.

| Layout | Weight files | Index |
| --- | --- | --- |
| Single safetensors | `model.safetensors` | None |
| Sharded safetensors | `model-00001-of-00002.safetensors` through the last shard | `model.safetensors.index.json` |
| Single PyTorch ZIP | `pytorch_model.bin` | None |
| Sharded PyTorch ZIP | `pytorch_model-00001-of-00002.bin` through the last shard | `pytorch_model.bin.index.json` |

The two-shard filenames illustrate the five-digit numbering convention.
The CLI supports up to 1,024 shards. It generates the expected filenames
locally and checks every tensor against the index's `weight_map`.
When both formats are present, safetensors takes priority. A broken
safetensors layout fails conversion without trying the other format.

### Model families

The CLI reads the model type and checks the declared class when present.
Run `--print-model-registry` for the JSON list of class, model type and GGUF
architecture triples. The table describes specific text model layouts.

<details>
<summary>Supported class and architecture mappings</summary>

| Hugging Face class | HF model_type | GGUF architecture |
| --- | --- | --- |
| `ApertusForCausalLM` | `apertus` | `apertus` |
| `ArceeForCausalLM` | `arcee` | `arcee` |
| `ArcticForCausalLM` | `arctic` | `arctic` |
| `BaiChuanForCausalLM`, `BaichuanForCausalLM` | `baichuan` | `baichuan` |
| `BailingMoeForCausalLM` | `bailing_moe` | `bailingmoe` |
| `BailingMoeV2ForCausalLM` | `bailing_moe` | `bailingmoe2` |
| `BambaForCausalLM` | `bamba` | `granitehybrid` |
| `BeamForCausalLM` | `beam` | `beam` |
| `Bienenelfe1ForCausalLM` | `bienenelfe1` | `bienenelfe1` |
| `BloomForCausalLM`, `BloomModel` | `bloom` | `bloom` |
| `ChatGLMForConditionalGeneration`, `ChatGLMModel` | `chatglm` | `chatglm` |
| `CodeShellForCausalLM` | `codeshell` | `codeshell` |
| `Cohere2ForCausalLM` | `cohere2` | `cohere2` |
| `Cohere2MoeForCausalLM` | `cohere2_moe` | `cohere2moe` |
| `CohereForCausalLM` | `cohere` | `command-r` |
| `DbrxForCausalLM` | `dbrx` | `dbrx` |
| `DeciLMForCausalLM` | `deci` | `deci` |
| `DeepseekForCausalLM` | `deepseek` | `deepseek` |
| `DeepseekV2ForCausalLM` | `deepseek_v2` | `deepseek2` |
| `DeepseekV3ForCausalLM` | `deepseek_v3` | `deepseek2` |
| `DomynEdgeForCausalLM` | `domynedge` | `domynedge` |
| `Dots1ForCausalLM` | `dots1` | `dots1` |
| `Ernie4_5ForCausalLM`, `Ernie4_5_ForCausalLM` | `ernie4_5` | `ernie4_5` |
| `Ernie4_5_MoeForCausalLM` | `ernie4_5_moe` | `ernie4_5-moe` |
| `FalconForCausalLM` | `falcon` | `falcon` |
| `FalconH1ForCausalLM` | `falcon_h1` | `falcon-h1` |
| `FalconMambaForCausalLM` | `falcon_mamba` | `mamba` |
| `FlintForCausalLM` | `flint` | `flint` |
| `GPT2LMHeadModel` | `gpt2` | `gpt2` |
| `GPTBigCodeForCausalLM` | `gpt_bigcode` | `starcoder` |
| `GPTNeoXForCausalLM` | `gpt_neox` | `gptneox` |
| `GPTRefactForCausalLM` | `gpt_refact` | `refact` |
| `Gemma2ForCausalLM` | `gemma2` | `gemma2` |
| `Gemma3ForCausalLM` | `gemma3_text` | `gemma3` |
| `Gemma4ForCausalLM` | `gemma4_text` | `gemma4` |
| `GemmaForCausalLM` | `gemma` | `gemma` |
| `Glm4ForCausalLM` | `glm4` | `glm4` |
| `Glm4MoeForCausalLM` | `glm4_moe` | `glm4moe` |
| `Glm4MoeLiteForCausalLM` | `glm4_moe_lite` | `deepseek2` |
| `GlmForCausalLM` | `glm` | `chatglm` |
| `GraniteForCausalLM` | `granite` | `granite` |
| `GraniteMoeForCausalLM` | `granitemoe` | `granitemoe` |
| `GraniteMoeHybridForCausalLM` | `granitemoehybrid` | `granitehybrid` |
| `GraniteMoeSharedForCausalLM` | `granitemoeshared` | `granitemoe` |
| `GraniteSWAForCausalLM` | `granite_swa` | `granite_swa` |
| `Grok1ForCausalLM`, `GrokForCausalLM` | `grok` | `grok` |
| `GroveMoeForCausalLM`, `modeling_grove_moe.GroveMoeForCausalLM` | `qwen3_moe` | `grovemoe` |
| `HrmTextForCausalLM` | `hrm_text` | `hrm_text` |
| `HunYuanDenseV1ForCausalLM` | `hunyuan_v1_dense` | `hunyuan-dense` |
| `HunYuanMoEV1ForCausalLM` | `hunyuan_v1_moe` | `hunyuan-moe` |
| `InternLM2ForCausalLM` | `internlm2` | `internlm2` |
| `JAISLMHeadModel` | `jais` | `jais` |
| `Jais2ForCausalLM` | `jais2` | `jais2` |
| `JambaForCausalLM` | `jamba` | `jamba` |
| `Kolibri1ForCausalLM` | `kolibri1` | `bienenelfe1` |
| `LFM2ForCausalLM`, `Lfm2ForCausalLM` | `lfm2` | `lfm2` |
| `LLaMAForCausalLM`, `LlamaForCausalLM` | `llama` | `llama` |
| `Lfm2MoeForCausalLM` | `lfm2_moe` | `lfm2moe` |
| `Lfm3ForCausalLM` | `lfm3` | `lfm3` |
| `MPTForCausalLM`, `MptForCausalLM` | `mpt` | `mpt` |
| `MaincoderForCausalLM` | `maincoder` | `maincoder` |
| `Mamba2ForCausalLM` | `mamba2` | `mamba2` |
| `MambaForCausalLM`, `MambaLMHeadModel` | `mamba` | `mamba` |
| `MellumForCausalLM` | `mellum` | `mellum` |
| `MiniCPM3ForCausalLM` | `minicpm3` | `minicpm3` |
| `MiniCPMForCausalLM` | `minicpm` | `minicpm` |
| `MiniMaxM2ForCausalLM` | `minimax_m2` | `minimax-m2` |
| `MistralForCausalLM` | `mistral` | `llama` |
| `MixtralForCausalLM` | `mixtral` | `llama` |
| `NanbeigeForCausalLM` | `nanbeige` | `nanbeige` |
| `NemotronForCausalLM` | `nemotron` | `nemotron` |
| `NemotronHForCausalLM` | `nemotron_h` | `nemotron_h` |
| `OLMoForCausalLM`, `OlmoForCausalLM` | `olmo` | `olmo` |
| `Olmo2ForCausalLM` | `olmo2` | `olmo2` |
| `Olmo3ForCausalLM` | `olmo3` | `olmo2` |
| `OlmoeForCausalLM` | `olmoe` | `olmoe` |
| `OpenELMForCausalLM` | `openelm` | `openelm` |
| `OrionForCausalLM` | `orion` | `orion` |
| `PLaMo3ForCausalLM`, `Plamo3ForCausalLM` | `plamo3` | `plamo3` |
| `PanguEmbeddedForCausalLM` | `pangu_embedded` | `pangu-embedded` |
| `Phi3ForCausalLM` | `phi3` | `phi3` |
| `PhiForCausalLM` | `phi` | `phi2` |
| `PhiMoEForCausalLM` | `phimoe` | `phimoe` |
| `PlamoForCausalLM` | `plamo` | `plamo` |
| `QWenLMHeadModel` | `qwen` | `qwen` |
| `Qwen2ForCausalLM` | `qwen2` | `qwen2` |
| `Qwen2MoeForCausalLM` | `qwen2_moe` | `qwen2moe` |
| `Qwen3ForCausalLM` | `qwen3` | `qwen3` |
| `Qwen3MoeForCausalLM` | `qwen3_moe` | `qwen3moe` |
| `Qwen3NextForCausalLM` | `qwen3_next` | `qwen3next` |
| `Qwen3_5ForCausalLM` | `qwen3_5_text` | `qwen35` |
| `Qwen3_5MoeForCausalLM` | `qwen3_5_moe_text` | `qwen35moe` |
| `RicursiveForCausalLM` | `ricursive` | `ricursive` |
| `SeedOssForCausalLM` | `seed_oss` | `seed_oss` |
| `SmallThinkerForCausalLM` | `smallthinker` | `smallthinker` |
| `SmolLM3ForCausalLM` | `smollm3` | `smollm3` |
| `StableLmForCausalLM` | `stablelm` | `stablelm` |
| `Starcoder2ForCausalLM` | `starcoder2` | `starcoder2` |
| `XverseForCausalLM` | `xverse` | `xverse` |
</details>

### Compatibility limits

- Use F32, F16 or BF16 text checkpoints. Pre-quantized inputs (including FP8),
  adapters, vision or audio wrappers and custom model implementations are excluded.
  A matching `auto_map` reference to a registered decoder is treated as data.
  The converter never loads Python modules from a model repository.
- Qwen 3.5, Gemma 3 and Gemma 4 require standalone text weights. Gemma 4 also
  needs a byte-fallback BPE `tokenizer.json`. Nemotron-H requires the dense
  Mamba, attention and MLP schedule. Image generators are outside this converter.
- Supported DeepSeek V2/V3 and GLM-4 MoE Lite layouts share `deepseek2`.
  They require compatible latent attention, routing, shared experts and at most
  one next-token prediction layer. DBRX uses flattened expert matrices.
  Cohere2 MoE excludes shared experts, QK normalization and NextN.
- LFM3 requires a standalone text checkpoint with compatible local and
  global rotary settings. HRM-Text requires a BPE `tokenizer.json` and
  uses causal prefill in this runtime. Its repeated layers share weights.
- Bienenelfe1 and Kolibri1 accept compatible floating-point inputs. A
  repository shipping FP8 weights and inverse scales still needs a separate
  floating-point checkpoint.
- Hybrid models validate the layer schedule and state dimensions. Granite
  hybrid and Bamba use 2x expansion. Prefer a single Mamba group for these
  families because normalization across groups varies between runtimes.
  Qwen hybrid layouts require equal linear attention key and value dimensions.
- Baichuan supports the 32-layer rotary and 40-layer ALiBi variants. JAIS
  requires the SwiGLU and ALiBi layout. OpenELM needs a matching tokenizer.
  Selected LongRoPE layouts require both short and long factor vectors.
  For Phi-3 and StarCoder2, a shorter sliding window limits exported context.
  Mistral and Mixtral require full attention across the advertised context.

For PyTorch files, the reader accepts a restricted subset of little-endian
`torch.save` ZIP and ZIP64 state dictionaries with stored entries and contiguous
tensors. It interprets recognized records as data. Unknown pickle globals and
reductions are rejected. Legacy non-ZIP pickle files and training checkpoints
containing optimizer state are unsupported. Use checkpoints from trusted sources.

### Tokenizers

Include a BPE `tokenizer.json`, a SentencePiece BPE `tokenizer.model`, or
`vocab.json` with `merges.txt`. Keep the matching `tokenizer_config.json`,
`special_tokens_map.json`, `added_tokens.json`, and `chat_template.jinja` when
provided by the publisher. The importer handles common byte-level split
patterns and Llama-style byte fallback. Custom normalization and arbitrary
tokenizer pipelines are outside the supported scope. A standalone Qwen
tiktoken file is insufficient. For PLaMo 3 provide `tokenizer.jsonl` with
all 256 byte tokens and a matching `tokenizer_config.json`.

## llama.cpp coverage

The reference is [llama.cpp v1.2.0](https://github.com/ggml-org/llama.cpp/tree/7b923e60af99239b876f33c192b736623ab573cf)
at commit `7b923e60af99`. The 187 named cases in `llama_model_mapping`
in `src/llama-model.cpp` use names from `src/llama-arch.cpp`. This count
includes encoders, auxiliary models, legacy names and the `clip` quantizer
placeholder. Each covered ID has at least one supported text layout.
All rows use the same runtime as the denominator.

| Converter version | GGUF IDs covered | Remaining IDs |
| --- | ---: | ---: |
| 0.2.0 | 42 | 145 |
| 0.3.0 | 85 | 102 |
| 0.3.1 | 89 | 98 |

### Added in 0.3.1

`beam`, `bienenelfe1`, `domynedge`, `flint`, `hrm_text`, `lfm3`, `ricursive`.

Eight new Hugging Face classes map to these seven IDs.
`Kolibri1ForCausalLM` and `Bienenelfe1ForCausalLM` both export `bienenelfe1`.

### Retained additions from 0.3.0

These 41 IDs were absent in 0.2.0 and remain available in 0.3.1.

- `apertus`, `baichuan`, `bailingmoe`, `bailingmoe2`, `chatglm`, `cohere2moe`, `dbrx`
- `deci`, `deepseek2`, `dots1`, `falcon-h1`, `glm4`
- `glm4moe`, `granite_swa`, `granitehybrid`, `grok`, `grovemoe`, `hunyuan-dense`, `hunyuan-moe`
- `internlm2`, `jais`, `jamba`, `lfm2`, `lfm2moe`, `minicpm`, `minicpm3`
- `minimax-m2`, `nanbeige`, `nemotron_h`, `openelm`, `pangu-embedded`, `phimoe`, `plamo`
- `plamo3`, `qwen`, `qwen35`, `qwen35moe`, `qwen3next`, `refact`, `smallthinker`
- `xverse`

### Remaining GGUF IDs

The general text converter does not export these 98 IDs. This includes
three deliberately excluded IDs and the legacy Kolibri1 output name.
The remaining 94 IDs cover other unsupported layouts and auxiliary models.

| Group | GGUF IDs |
| --- | --- |
| Excluded from conversion | `exaone`, `exaone4`, `exaone-moe` |
| Legacy output name | `kolibri1` |
| Pending further decode checks | `plamo2`, `plm` |
| Embedding, encoder and sequence-to-sequence models | `bert`, `eurobert`, `gemma-embedding`, `gemma-embedding2`, `jina-bert-v2`, `jina-bert-v3`, `llama-embed`, `modern-bert`, `neo-bert`, `nomic-bert`, `nomic-bert-moe`, `t5`, `t5encoder` |
| Vision, OCR and multimodal models | `chameleon`, `clef-omni`, `clip`, `cogvlm`, `deepseek2-ocr`, `hunyuan_vl`, `paddleocr`, `qwen2vl`, `qwen3vl`, `qwen3vlmoe`, `sensenova_u1` |
| Audio and speech models | `cohere_asr_v2`, `kokoro`, `moshi`, `pockettts`, `qwen3tts`, `tiny-voca`, `wavtokenizer-dec`, `zonos3` |
| Draft and assistant models | `dflash`, `eagle3`, `gemma4-assistant` |
| Recurrent and diffusion models | `arwkv7`, `dream`, `llada`, `llada-moe`, `rwkv6`, `rwkv6qwen2`, `rwkv7` |
| Other layouts (A–G) | `afmoe`, `bailingmoe3`, `bitnet`, `clef`, `clef2`, `clover_moe`, `deepseek32`, `deepseek4`, `deepseek41`, `dots3note`, `ergo`, `gemma3n`, `glm-dsa`, `glm5-next`, `gpt-oss`, `graniteswitch` |
| Other layouts (H–M) | `hy_v3`, `hy_v4`, `hy_v4_flash`, `inkling2`, `inkling2_loop`, `k2-horizon`, `kimi-k3`, `kimi-k31`, `kimi-linear`, `laguna`, `limite`, `llama4`, `maion-coder`, `maple`, `metis16`, `mimo2`, `minicpm5_moe`, `minimax-01`, `minimax-m3`, `mistral-large4`, `mistral3`, `mistral4`, `muse-glimmer`, `muse-spark` |
| Other layouts (N–Z) | `nemotron_h_moe`, `qwen4exp`, `raon1`, `rnd1`, `spark2_5`, `step35`, `talkie`, `vllm-decision2`, `xing4_0`, `zaya1` |

### Validation scope

Each of the 111 registered classes was exercised with a small synthetic
checkpoint through conversion, artifact validation, reuse and CPU-only
loading in llama.cpp v1.2.0. A three-token decode returned finite logits
for each class. Aliases can share a fixture. For every class, single and
two-shard safetensors and PyTorch ZIP inputs produced byte-identical GGUF
files with the same model name. These checks cover file layouts and basic
runtime compatibility. They do not establish agreement with the original
model's logits, trained-model quality or coverage of every tokenizer variant.

## How conversion works

1. [Source readers](src/source.rs) inventory tensor names, shapes, types and
   byte offsets. The [PyTorch reader](src/source/pytorch.rs) reads storage
   records in place without extracting the archive.
2. [Model planning](src/model.rs) dispatches to the dense decoder path,
   [classic decoders](src/classic.rs), [MoE decoders](src/experts.rs),
   [packed projections](src/decoders.rs), [DBRX and Cohere2 MoE](src/more_moe.rs),
   [latent attention](src/latent.rs), [DeepSeek MLA](src/deepseek.rs),
   [hybrids](src/hybrid.rs), [LFM2](src/liquid.rs), [PLaMo](src/plamo.rs),
   [Gemma](src/gemmas.rs) and [state-space models](src/ssm.rs).
   The planner checks tensor names, dimensions, ties and source layouts.
   [Tokenizer import](src/tokenizer.rs)
   preserves token IDs, special tokens and the default chat template when available.
3. [The writer](src/writer.rs) streams bounded chunks, transposes tiles,
   reorders projections and combines expert weights in routing order. It quantizes
   rows in blocks of 32 values, with one FP16 scale and 32 signed bytes per
   block. Norms, biases and unaligned matrices use F32. Q8_0 is lossy.

## Development

```sh
cargo fmt --check
cargo test --locked
```

The synthetic tests include equivalent single and sharded inputs, malformed
indexes, unsupported pickle records, rotary mappings and quantization.
For a trained model, compare the token IDs and special tokens with the source
tokenizer, then load the result with a compatible GGUF runtime. Record the
source revision, runtime build, prompt, and sampling settings when reporting
output differences. A successful file write alone does not establish inference quality.

## Acknowledgments

**[desklemur-dev](https://github.com/desklemur-dev)** leads project design,
defines validation criteria and approves changes.

**[OpenAI Codex](https://github.com/codex)** assisted with the Rust checkpoint
readers, tensor mappings, tokenizer import, GGUF writer, tests and documentation.

See [contributions and attribution](CONTRIBUTION.md) for details.

## License

The converter is released under the [MIT License](LICENSE). The desktop app
and any model assets are distributed separately. Dependency information is
in [third-party notices](THIRD_PARTY_NOTICES.md).
