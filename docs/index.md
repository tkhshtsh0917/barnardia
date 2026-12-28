---
title: Reranking and evidence selection
hide:
  - navigation
  - toc
---

<div class="barnardia-hero" markdown>

# ![Barnardia](../assets/wordmark.svg) {#barnardia}

Listwise reranking and evidence selection for search and RAG.

[Get started](#quickstart){ .md-button .md-button--primary }
[Python API](reference/python.md){ .md-button }

</div>

## Quickstart

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then
paste this into a shell. `uvx` fetches Barnardia from PyPI and runs it in
an isolated environment. The demo works from any directory and needs no
model or API key.

```sh
uvx barnardia fake <<'JSON'
{
  "candidates": [
    {"id": "orange", "text": "An orange is a citrus fruit."},
    {"id": "apple", "text": "An apple is a pome."}
  ],
  "window_size": 2,
  "quota": 1,
  "top_k": 1
}
JSON
```

The `fake` command preserves input order within each window. This request
uses one window and returns its first candidate.

```json
{"ids":["orange"],"provenance":["FinalWindow"],"complete":true,"reason":null}
```

`ids` gives the selected candidates in rank order. `provenance` records where
each candidate was selected, and `complete` reports whether the schedule
finished.

Run `uvx barnardia --help` to see the commands, or follow the
[HTTP setup guide](http-runtime.md#http-ranking) to rerank with a model.
To use Barnardia in your Python environment, run
`python -m pip install barnardia` and follow the [Python guide](python.md).

To see selection favor a less redundant candidate, try the
[offline evidence example](evidence-selection.md#try-evidence-selection).

The [PyPI release](https://pypi.org/project/barnardia/#files) provides CPython
3.11–3.15 wheels for Apple Silicon macOS and Linux x86-64 and ARM64. A
compatible wheel runs without a Rust toolchain. Building from source requires
Rust and a C compiler.

## Guides

| Guide | Topics |
| --- | --- |
| [CLI and serving](commands.md) | One-shot ranking, REST, gRPC, MCP, training, and benchmarks |
| [Reranking schedules](schedules.md) | Fixed and hierarchical Deal, repair windows, sliding windows, and Blitz |
| [HTTP runtime](http-runtime.md) | Endpoint setup, budgets, retries, vLLM preflight, and FIRST |
| [Trace recording and replay](replay.md) | Usage accounting, replay verification, and trace handling |
| [Python library](python.md) | Installation, synchronous and async ranking, and cancellation |
| [Evidence selection and evaluation](evidence-selection.md) | MMR, submodular selection, xQuAD, coverage constraints, nDCG, and UDCG |
| [Model training](training.md) | Listwise and setwise objectives, Japanese datasets, distillation, and export |
| [Contributing](contributing.md) | Project layout and local checks |

- [Compatibility](compatibility.md) covers the supported API, CLI, replay, and model boundaries.

## API reference

- [Python runtime](reference/python.md)
- [Rust crates](reference/rust.md)
