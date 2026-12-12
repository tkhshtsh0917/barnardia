---
hide:
  - navigation
  - toc
---

<div class="barnardia-hero" markdown>
<div markdown>

# Barnardia

Listwise reranking and evidence selection for search and RAG.

[Get started](http-runtime.md#http-ranking){ .md-button .md-button--primary }
[Python API](reference/python.md){ .md-button }

</div>

![Barnardia flower spike](assets/logo.svg)

</div>

## Try the CLI

From a checkout with Rust installed, run the offline example:

```sh
uvx --from . barnardia fake < examples/fake-request.json
```

To call a model, follow the [HTTP setup guide](http-runtime.md#http-ranking).
To integrate with a Python application, start with the [Python guide](python.md).

## Guides

| Guide | Topics |
| --- | --- |
| [CLI and serving](commands.md) | One-shot ranking, REST, gRPC, MCP, training, and benchmarks |
| [Reranking schedules](schedules.md) | Fixed and hierarchical Deal, repair windows, sliding windows, and Blitz |
| [HTTP runtime](http-runtime.md) | Endpoint setup, budgets, retries, vLLM preflight, and FIRST |
| [Trace recording and replay](replay.md) | Usage accounting, replay verification, and trace handling |
| [Python bindings](python.md) | Building the wheel, synchronous and async ranking, and cancellation |
| [Evidence selection and evaluation](evidence-selection.md) | MMR, submodular selection, xQuAD, coverage constraints, nDCG, and UDCG |
| [Model training](training.md) | Listwise and setwise objectives, Japanese datasets, distillation, and export |
| [Contributing](contributing.md) | Project layout and local checks |

- [Compatibility](compatibility.md) covers the supported API, CLI, replay, and model boundaries.

## API reference

- [Python runtime](reference/python.md)
- [Rust crates](reference/rust.md)
