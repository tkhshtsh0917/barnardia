# Python library and CLI

[Documentation home](index.md)

Install from the repository root with a Rust toolchain and C compiler.

```sh
python -m pip install .
python -m barnardia --version
```

This installs the Python library and the `barnardia` command. Add the
`training` extra to train or run local ranking heads. The default install
is sufficient for endpoint inference, replay, and evidence selection.

After installation, Python can import Barnardia from the repository root or
from another directory. Use `python -m pip install -e .` if you are editing
the source. To build a wheel for distribution, follow the
[release build and audit procedure](contributing.md#build-and-audit-distribution-wheels).

```python
from barnardia import Reranker

ranker = Reranker(base_url="http://127.0.0.1:8000/v1", model="your-model", api_key="your-key")
execution = ranker.rerank(
    {
        "query": "Which document answers the question?",
        "candidates": [{"id": "a", "text": "A"}, {"id": "b", "text": "B"}],
        "window_size": 20,
        "quota": 4,
        "top_k": 2,
    }
)
```

`await ranker.arerank(request)` runs the same synchronous Rust execution in a
worker thread. A `Reranker` shares its HTTP connection pool across calls.
Calling synchronous `rerank` from a running event loop raises an error directing
the caller to `arerank`, avoiding accidental event-loop blocking.
Cancelling the Python await signals the worker to stop queued work, retry waits,
and in-flight HTTP requests. The await raises `CancelledError` immediately;
worker cleanup occurs asynchronously. A provider may continue processing or
charge for a request already sent, even after the client cancels it. Rust users
can pass a `CancellationToken` in `ExecutionLimits`; sent attempts with unknown
usage retain their reservation in a returned execution record.
The current Rust execution methods are synchronous; call them from a blocking
thread rather than directly inside an existing Tokio runtime.
Pass `max_inflight` to `Reranker` to limit simultaneous HTTP attempts across
calls sharing that instance. Each query's deadline includes waiting for a
permit. The limit is per client instance, not process-wide or cross-process;
`max_concurrency` separately limits preliminary windows within one query.
