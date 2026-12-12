![Barnardia · Reranking and evidence selection](https://raw.githubusercontent.com/tkhshtsh0917/barnardia/main/assets/social-preview.png)

# Barnardia

**Rerank search results and select evidence for RAG.**

Barnardia takes candidates from your search system and decides which ones
belong at the top. Run it against a model you already serve, or train your
own reranker with the Python toolkit.

- **Rerank large candidate pools.** Compare documents in windows, then rerank
  the finalists. Choose from Deal, sliding windows, and Blitz.
- **Control model calls.** Set deadlines and budgets, get an explicit fallback
  when ranking is incomplete, and replay a recorded run.
- **Select evidence and train models.** Use offline selectors for relevance,
  diversity, and coverage, or train and evaluate listwise and setwise models.

## Try it

Install the Python package with `python -m pip install barnardia`, or try
the CLI with `uvx barnardia --help`.

From a checkout with Python, Rust, and a C compiler, run the offline example.

```sh
uvx --from . barnardia fake < examples/fake-request.json
```

The fake ranker preserves candidate order within each window. Use it to see
the result format and scheduling behavior before connecting a model.

To rank with an OpenAI-compatible endpoint that supports JSON Schema responses:

```sh
export BARNARDIA_BASE_URL=http://127.0.0.1:8000/v1
export BARNARDIA_MODEL=your-model
uvx --from . barnardia rerank < examples/deal-request.json
```

Set `BARNARDIA_API_KEY` if your endpoint requires authentication. For OpenAI
Structured Outputs, see the [schema compatibility settings](https://tkhshtsh0917.github.io/barnardia/http-runtime/#structured-output-compatibility). The
[example request](https://github.com/tkhshtsh0917/barnardia/blob/main/examples/deal-request.json) runs two preliminary windows and
one final window. The response includes ranked IDs, per-item provenance, and
`complete`, which tells you whether the schedule finished.

For training, install the `training` extra with `python -m pip install '.[training]'`.
Use `barnardia train` for training and `barnardia rerank --head` for local inference.

See [CLI commands and serving protocols](https://tkhshtsh0917.github.io/barnardia/commands/) for REST, gRPC, MCP, and end-to-end benchmarking.

## Explore further

[Browse the documentation and API reference](https://tkhshtsh0917.github.io/barnardia/).

- [Use Barnardia from Python](https://tkhshtsh0917.github.io/barnardia/python/) or [configure an HTTP endpoint](https://tkhshtsh0917.github.io/barnardia/http-runtime/)
- [Choose a schedule](https://tkhshtsh0917.github.io/barnardia/schedules/), [replay runs](https://tkhshtsh0917.github.io/barnardia/replay/), or [select evidence](https://tkhshtsh0917.github.io/barnardia/evidence-selection/)
- [Train and evaluate a reranker](https://tkhshtsh0917.github.io/barnardia/training/)
- [Contribute](https://tkhshtsh0917.github.io/barnardia/contributing/) or browse the [documentation index](https://tkhshtsh0917.github.io/barnardia/)

Barnardia source code is licensed under [Apache 2.0](https://github.com/tkhshtsh0917/barnardia/blob/main/LICENSE). External
model weights and datasets have their own terms.

The earlier split packages and their release artifacts are available in the
[public archive](https://github.com/tkhshtsh0917/barnardia-legacy/releases).
