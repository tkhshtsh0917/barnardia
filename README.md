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

With [uv](https://docs.astral.sh/uv/getting-started/installation/) installed,
paste this into a shell. `uvx` fetches Barnardia from PyPI. You can run the
example from any directory, and it needs no model or API key.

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

The demo preserves the input order, so the first candidate is returned.

```json
{"ids":["orange"],"provenance":["FinalWindow"],"complete":true,"reason":null}
```

Run `uvx barnardia --help` to see the commands. To use Barnardia in your
Python environment, run `python -m pip install barnardia`.

Use a [local cross-encoder](https://tkhshtsh0917.github.io/barnardia/commands/#rank-with-a-local-cross-encoder)
to score candidates on your machine, or connect to a model you already serve.

## Explore further

[Read the quickstart](https://tkhshtsh0917.github.io/barnardia/#quickstart) · [PyPI](https://pypi.org/project/barnardia/)

- [Use Barnardia from Python](https://tkhshtsh0917.github.io/barnardia/python/) or [configure an HTTP endpoint](https://tkhshtsh0917.github.io/barnardia/http-runtime/)
- [Run the CLI or serve over REST, gRPC, or MCP](https://tkhshtsh0917.github.io/barnardia/commands/)
- [Choose a schedule](https://tkhshtsh0917.github.io/barnardia/schedules/), [replay runs](https://tkhshtsh0917.github.io/barnardia/replay/), or [select evidence](https://tkhshtsh0917.github.io/barnardia/evidence-selection/)
- [Train and evaluate a reranker](https://tkhshtsh0917.github.io/barnardia/training/)
- [Contribute](https://tkhshtsh0917.github.io/barnardia/contributing/) or browse the [API reference](https://tkhshtsh0917.github.io/barnardia/#api-reference)

Barnardia source code is licensed under [Apache 2.0](https://github.com/tkhshtsh0917/barnardia/blob/main/LICENSE). External
model weights and datasets have their own terms.

The earlier split packages and their release artifacts are available in the
[public archive](https://github.com/tkhshtsh0917/barnardia-legacy/releases).
