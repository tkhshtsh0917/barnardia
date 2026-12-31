# HTTP runtime

[Documentation home](index.md)

## HTTP ranking

The HTTP mode uses an OpenAI-compatible `/chat/completions` endpoint and JSON
Schema output. Set `BARNARDIA_API_KEY` if your endpoint requires
authentication. To try the CLI before connecting a model, see the
[quickstart](index.md#quickstart).

```sh
export BARNARDIA_BASE_URL=http://127.0.0.1:8000/v1
export BARNARDIA_MODEL=your-model
uvx barnardia rerank --query 'Which fruit is citrus?' \
  --candidate 'An orange is a citrus fruit.' --candidate 'An apple is a pome.' --top-k 1
```

Start with fixed Deal for multiple windows and structured permutations on
endpoints that support JSON Schema. Download
[deal-request.json](https://raw.githubusercontent.com/tkhshtsh0917/barnardia/v0.1.0/examples/deal-request.json)
to run two preliminary windows and one final window. Set `window_size` and
`quota` so the final window can hold every finalist and still return the
requested `top_k`.

```sh
uvx barnardia rerank --input deal-request.json
```

Use the same JSON with Python's `Reranker.rerank`:

```python
import json
from pathlib import Path

from barnardia import Reranker

ranker = Reranker(base_url="http://127.0.0.1:8000/v1", model="your-model")
execution = ranker.rerank(json.loads(Path("deal-request.json").read_text()))
result = execution["result"]
if result["complete"]:
    print(result["ids"])
else:
    print(result["ids"], result["reason"])
```

The completion flag distinguishes a successful ranking from a fallback.
Inspect the call trace to identify unsent windows and unknown usage. Enable
`BARNARDIA_TRACE=1` to include the call trace in the CLI output.

Preliminary windows are processed in batches of up to five concurrent requests
(configurable with the positive `max_concurrency` request field),
followed by a final request. After a failed preliminary batch, later batches
are recorded as unsent and the final request is skipped. Already started
requests in the failed batch are retained in the trace. Once any window
fails, peers skip or leave retry backoff. Initial requests and retries
already in flight can still finish. Every response must
contain a complete permutation.
Invalid responses, HTTP errors and timeouts return the retrieval-order prefix
with an incomplete status. The HTTP client uses a 120-second timeout per request,
does not follow redirects. Optional max_retries enables bounded retries for HTTP 429, 502, 503 and 504. max_http_attempts bounds sends across windows, including retries. Retry-After supports seconds and HTTP dates; retry waits add random jitter of up to 250 ms. A wait longer than the remaining deadline stops retries. Transport timeouts are not retried. Attempt usage may be unknown. Deployments must
account for model context limits and usage separately.

HTTP input optionally accepts `max_calls`, `deadline_ms`, and
`max_candidate_chars`. Unknown request and reservation fields are rejected.
The call limit counts planned window requests, including
requests that fail. The deadline bounds each HTTP timeout using the remaining
time. Candidates exceeding the character limit cause their window to fail
without sending it. The character limit counts Unicode scalar values, not model
tokens. Usage reported by the provider is recorded separately.
The optional `max_request_bytes` rejects a window before sending when the
serialized JSON body exceeds the specified byte count. It includes the query,
candidate text, schema, and JSON escaping, but excludes HTTP headers and is
not a tokenizer or model-context limit.
Set `truncate_candidate_chars` to apply the same prefix length to each
candidate before scheduling. It counts Unicode scalar values, not tokens or
grapheme clusters, and may remove evidence. Trace windows contain the truncated
text; use the same option during replay. `max_candidate_chars` is checked after
truncation. This setting does not truncate the query.

An optional `reservation` object can bound the sum of caller-provided
per-attempt reservations across concurrent requests and retries:

```json
{"input_per_attempt": 4096, "output_per_attempt": 1024,
 "max_input": 24576, "max_output": 6144}
```

Each HTTP attempt reserves both quantities atomically before sending. The
reservation is retained after failure, timeout, or missing usage; it is not
reduced to reported usage. `input_per_attempt` must be positive and
`output_per_attempt` must cover the requested output limit. First-token ranking
requests one output token. Execution records include the
reserved amounts and flag `known_usage_exceeded` if reported prompt or
completion usage exceeds a per-attempt reservation. Once such an overrun is
observed, further reservations are rejected; concurrent requests already sent
can still finish.

Optionally add a `pricing` object with `input_per_million`,
`output_per_million`, and `max_cost`. All three use nanounits of one chosen
currency (one billion nanounits per currency unit). Each attempt reserves the
sum of input and output upper-bound costs, rounded up to a whole nanounit.
Arithmetic overflow or exceeding the cost reservation limit rejects the send.
`cost_available` is false when no priced reservation has been made, so a zero
amount in that state must not be interpreted as free usage.

These limits are accounting limits on declared reservations. By default the runtime does
not tokenize the rendered request or verify provider billing semantics, so the
caller must establish that the input bound, output bound, and provider behavior
are valid. In particular this feature alone does not guarantee an actual token
or monetary cap. The caller is responsible for supplying valid upper-bound
prices and accounting for extra charges, taxes, and pricing tiers.

Both the CLI and Python request accept `timeout_ms` (per HTTP attempt,
default 120000), `max_tokens` (default 1024), and `structured` (default
`true`). Set `structured` to `false` for endpoints that do not support JSON
Schema response formats; the response is still strictly validated as a full
permutation. An overall `deadline_ms` may impose a shorter timeout.
`max_response_bytes` limits the HTTP response body (default 1 MiB), including
chunked responses. Exceeding it fails the window; usage may be unknown.

### Optional vLLM tokenization preflight

A self-hosted vLLM deployment can opt into a separate `/tokenize` request before
each generation window by adding this object to the CLI or Python request:

```json
"vllm_tokenize": {
  "url": "http://127.0.0.1:8000/tokenize",
  "max_context_tokens": 8192,
  "max_preflight_attempts": 20
}
```

The tokenize URL must share the generation endpoint's origin; redirects are
not followed. The request sends the same model, messages and response format,
so it sends candidate text to the server an additional time. Its count and
token array must agree, and count plus `max_tokens` must fit both context
limits; an input reservation, if supplied, must cover the measured count.
Failure stops that window before generation. The count assumes the tokenizer,
model, chat template and server revision remain consistent between requests;
verify that assumption against the actual server's reported prompt usage. A reported mismatch fails the window,
sets `reservations.preflight_mismatch_detected`, and blocks further sends under
that execution. In-flight sends can still finish. A missing usage value stays
unknown.
This profile was verified against vLLM 0.35.0 on ARM CPU with a small test model.
Recheck prompt usage for the model and configuration you deploy.

Preflight has its own per-execution `max_preflight_attempts` budget and appears
in `reservations.preflight_attempts` and each call's `preflight` trace. It uses
the same timeout, deadline, cancellation, response limit and shared connection
permit as generation. `max_http_attempts`, token reservations, usage summaries
and price reservations cover generation only: tokenization charges, if any,
are unknown and require separate accounting. Verified replay checks the profile
and rendered generation request fingerprint; replay does not send requests.

By default malformed permutations fail and return the retrieval-order fallback.
For deal and top-window schedules, `best_effort: true` allows a valid JSON
ranking with missing, repeated, or unknown IDs to retain its unique valid IDs
as a partial observation. Only a partial final window (or the sole window) can
be displayed this way: valid observed IDs come first, then remaining finalists
in original retrieval order. The result remains incomplete, and provenance
distinguishes `PartialWindow` from `RetrievalOrder`. Preliminary partials do not
enter the final window; graph and setwise schedules never infer edges from
partial output. Use the same `best_effort` setting during replay.
### Chat completion request profile

For models that reject `temperature` or require `max_completion_tokens`,
set `request_profile` in the request, for example
`{"omit_temperature": true, "max_completion_tokens": true}`. The latter
uses the existing `max_tokens` value and output reservation as the requested
completion bound. The default continues to send `temperature: 0` and
`max_tokens`. Profile settings are included in verified replay through the
rendered request. Provider billing and model support must be checked for the
actual endpoint.

Set `request_profile.reasoning_effort` to send the corresponding Chat
Completions parameter on endpoints that accept it. For example, select
`"none"` when the model requires it to return logprobs. This option also
applies to the permutation fallback and is included in the request fingerprint.

### First-token logprob ranking

Set `fallback_to_permutation: true` on a scheduled request to try one
permutation call on the same endpoint when first-token logprobs are missing
or unusable, or when HTTP 400/422 explicitly reports the logprobs parameter
as unsupported. Both attempts share the HTTP attempt budget, time limit,
and reservations. The fallback requires a reservation large enough for the
permutation response if a token budget is configured. This mode is available
without tokenization preflight.

`request_profile.first_tokens` enables an experimental first-token ranking
path, for example `["A", "B", "C"]`. The first N distinct strings label the
N candidates in each window. The caller must verify using the endpoint's
exact tokenizer and chat template that each label corresponds to a unique
single token at the output position, including whitespace and token prefix.
This runtime does not inspect the tokenizer. A model must also be appropriate
for first-token ranking; token probabilities are context-dependent and should
not be compared across windows.

The path requests one output token and defaults to 20 top logprobs. Set
`request_profile.top_logprobs` between the window size and 20 for providers
with a lower limit. Every candidate's
exact token string must occur once with a finite nonpositive logprob in that
position, otherwise the window fails without fabricating a ranking. The
20-candidate maximum is a request bound, not a guarantee that the provider
returns every candidate among its top 20 tokens. The path uses the same
budgets and trace as permutation generation. The caller should evaluate it
against complete permutation generation on the target model and endpoint.

For endpoints that occasionally return malformed ranking JSON or an invalid
permutation, `request_profile.retry_invalid_ranking: true` enables retries
within `max_retries`. A completion that does not end normally is also
retryable in this mode. Every retry consumes the same attempt, token, cost and
deadline budgets as an initial send and is included in the trace. This option
does not retry partial observations accepted through `best_effort` or missing
first-token logprobs. Retries may return the same invalid response, especially
with deterministic decoding.

Set `request_profile.temperature` to a finite value between 0 and 2 to use a
nondefault sampling temperature. It cannot be combined with
`omit_temperature: true`. The default remains zero. A nonzero temperature may
change retry outcomes and rankings, so record it when comparing runs.

For endpoints that support `chat_template_kwargs.enable_thinking`, the optional
`request_profile.enable_thinking` passes that value to both chat generation and
vLLM tokenization preflight. Endpoint support and the resulting template must
be verified for the chosen model. FIRST-style token IDs must be validated at
the actual generation position, including the thinking-mode setting.

For vLLM versions that support candidate-specific logprobs, provide
`request_profile.first_token_ids` alongside `first_tokens`. The runtime
requests those vocabulary IDs and matches responses by ID. Provide one
distinct ID for each label used by the window, verified against the serving
tokenizer and output prefix. Omit `top_logprobs` in this mode. This path
was tested against vLLM 0.35.0. See the [vLLM chat protocol](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/entrypoints/openai/chat_completion/protocol.py).

### Structured output compatibility

OpenAI's Structured Outputs guide lists `minItems` and `maxItems` for
arrays and does not list `uniqueItems`. Set
`request_profile.omit_schema_unique_items: true` for OpenAI and other
endpoints that reject that keyword. Some endpoints or model variants also
require `request_profile.omit_schema_array_bounds: true`.
The runtime always validates the exact permutation length and checks for
duplicate, missing, and unknown IDs.
[OpenAI Structured Outputs guide](https://developers.openai.com/api/docs/guides/structured-outputs?api-mode=chat#supported-schemas)

## Use the same upstream limits in evaluation and serving

Pass the same options to `bench --kind endpoint`, `serve` (HTTP, gRPC or
MCP), and `rerank`. For example, with `BARNARDIA_BASE_URL` and
`BARNARDIA_MODEL` set, use a panel of 100 candidates per query:

```sh
set -- --schedule deal --window-size 20 --quota 4 \
    --max-inflight 8 --max-concurrency 3 --max-calls 6 \
    --max-http-attempts 8 --max-retries 1 --timeout-ms 3000 --deadline-ms 9000
barnardia bench --kind endpoint "$@" --output run panel.jsonl
barnardia serve http "$@"
```

| Flag | Scope | Default |
| --- | --- | --- |
| `--max-inflight` | Concurrent upstream attempts sharing one client | Unbounded |
| `--max-concurrency` | Parallel windows within one query where supported | 5 |
| `--max-calls` | Logical model calls per query | Unbounded |
| `--max-http-attempts` | Generation attempts including retries per query | Unbounded |
| `--max-retries` | Additional retries per window | 0 |
| `--timeout-ms` | Each HTTP attempt | 120000 |
| `--deadline-ms` | Upstream execution of one query | Unbounded |

Use positive integers for CLI flags. Calls, attempts and retries also accept zero.
Limits are endpoint-only. Server clients cannot override them. For JSON
`rerank` requests, specify each limit once, either as a flag or a request
field with underscores. The shared `--max-inflight` belongs only on the CLI.
An optional limit set to JSON `null` keeps the runtime default, so
`"max_http_attempts": null` allows sends. Use `0` to prevent generation attempts.
Repeated limit flags and duplicate JSON fields are rejected. A field set to
`null` still conflicts with the same flag. Keep schedule fields in the
JSON when using stdin or `--input`.

With any limit flag, the endpoint benchmark adds `endpoint_limits` (explicit
settings only) and per-row `recorded_windows` and `http_attempts`. Recorded
windows can include unsent work. Inspect `result.complete`, `result.reason`
and `usage_summary` before comparing quality. Unknown usage can leave
known token counts below actual usage. These settings do not cap billing,
inbound queues, concurrent processes or work already accepted by the provider.
The benchmark processes queries sequentially. Test concurrent traffic
separately against the deployed service.
