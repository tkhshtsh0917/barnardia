# Trace recording and replay

[Documentation home](index.md)

Set `BARNARDIA_TRACE=1` for HTTP mode to emit an execution object containing
the result, each window, its observation, whether sending was attempted, and
provider-reported token usage. Missing usage after a sent request remains unknown.
Window records contain document text. Treat them as sensitive application data.

An execution also includes `usage_summary`, which sums provider-reported
usage across every attempt, including retries, without counting the final
call-level copy twice. Missing token fields count as unknown independently;
`unknown_send_calls` reports records whose send status could not be determined.
Known totals are lower bounds and cannot enforce a token or billing cap.
An overflow saturates the affected total and sets `overflowed`. A summary
missing from a deserialized trace has `available: false`.
Execution `elapsed_ms` measures wall time from scheduling through completion;
each HTTP attempt records its elapsed time and any requested retry backoff.
These values do not separate connection, provider processing, and queue time.

To replay, provide the original candidates and schedule options plus the recorded
`calls` array in a request to `barnardia replay`. Each recorded window
must match the schedule, including candidate text and order. Replay uses the
recorded observations and does not contact the endpoint. Token usage is
`null` when the provider did not report it.

Sent-call records include a SHA-256 fingerprint of the rendered request,
endpoint URL, response size limit, and partial-output policy. For an additional consistency check,
set `verify_replay: true`, supply the original `query` and request options,
and set `BARNARDIA_BASE_URL` and `BARNARDIA_MODEL` to their original values.
Verification requires fingerprints for sent calls, a known send status, and
at least one sent call. This detects accidental request changes; the hash is not a
signature and does not authenticate the trace, model revision, provider
behavior, or account behind the API key. Hashes may reveal low-entropy inputs
through guessing and should be protected along with trace data.
Verify traces with the Barnardia version that recorded them. Ordinary
observation replay can be used when request fingerprints are incompatible.

## In-memory window replay

For a local cross-encoder, explicitly pass a Rust schedule to score each
window separately. Omit the schedule for the single full-pool pass. A local
two-model cascade and a window schedule are mutually exclusive.

```sh
BARNARDIA_TRACE=1 barnardia rerank --cross-encoder ./model \
  --schedule deal --window-size 20 --quota 4 < request.json > recorded.json
```

For this example, supply 100 candidates and top_k 10. The CLI request file
contains query, candidates and top_k. Include the schedule when replaying.

```python
import json
from pathlib import Path

from barnardia import WindowReranker

request = json.loads(Path("request.json").read_text())
request.update(schedule="deal", window_size=20, quota=4)
recorded = json.loads(Path("recorded.json").read_text())
assert WindowReranker.replay(request, recorded["trace"]) == recorded["result"]
```

Use the same model and schedule flags with `serve` or `bench --kind local`.
The benchmark records the total number of scored pairs including repeated
finalists and includes trace construction in its timings. In Python,
`WindowReranker(callback).record(request)` creates the same record.
The local trace stores request and window hashes and ordered IDs. It can
reveal sensitive information and is not signed. Replay checks the schedule
and permutations, not the model identity or the truth of its predictions.
Use the Python replay method above for local traces. The HTTP replay command
uses a different format.

When top_k is omitted, add the candidate count as top_k to the replay
request. For Deal, specify a top_k that fits the final window.
