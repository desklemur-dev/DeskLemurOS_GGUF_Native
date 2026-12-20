# Contributions and attribution

## Human and AI contributions

| Participant | Contributions |
| --- | --- |
| Project owner [desklemur-dev](https://github.com/desklemur-dev) | Project direction, architecture and portability requirements, choice of source formats, model validation criteria, and MIT licensing decision. |
| [OpenAI Codex](https://github.com/codex) | AI-assisted development of the Rust checkpoint readers, tensor mappings, tokenizer import, Q8_0 writer, CLI, test cases, and documentation. |

## Contributing

Keep the converter usable from a clean Rust checkout with a local checkpoint.
No Python environment, model downloads, remote code, or inference service should
be needed for the converter or its unit tests.

For a new model layout, document the mapping from source names and shapes to
GGUF and explain any required permutations. Include a small synthetic test for
the supported layout and one malformed case. Check that single and indexed
inputs give the same result for equivalent weights. Record the model revision,
reader version, and inference settings separately when reporting a real model run.

Keep model weights, private data, generated GGUF files, and build outputs out
of the repository. Use permissively licensed dependencies and update the lockfile
and dependency notices together. Contributions to this project use the MIT License.
