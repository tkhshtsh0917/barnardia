# Rerank, serve, train, and benchmark

Run the published CLI with `uvx barnardia --help`. For a demo that needs
no model, start with the [quickstart](index.md#quickstart).

For development, run the CLI from a checkout with a Rust toolchain and C
compiler, or pass a compatible wheel directly.

```sh
uvx --from . barnardia --help
uvx --from /path/to/barnardia.whl barnardia --version
```

## Rerank one candidate list

Set `BARNARDIA_BASE_URL` and `BARNARDIA_MODEL`, or pass `--base-url` and
`--model`. Supply credentials through `BARNARDIA_API_KEY` when required.

```sh
uvx barnardia rerank --query 'Which fruit is citrus?' \
  --candidate 'Orange is a citrus fruit.' --candidate 'An apple is a pome.' --top-k 1
```

Inline candidates receive string IDs starting at 1. For original document
IDs, per-request budgets, or an exact schedule configuration, pass a JSON
request on stdin or via `--input`. The Rust scheduler constructs the windows
and merges model observations. OpenAI and vLLM use the configured
chat-completions endpoint. Anthropic offers a chat-completions compatibility
endpoint with provider-specific feature and credential requirements.
[Endpoint configuration](http-runtime.md) · [Anthropic compatibility](https://platform.claude.com/docs/en/cli-sdks-libraries/libraries/openai-sdk)

For a multi-window request, download [deal-request.json](https://raw.githubusercontent.com/tkhshtsh0917/barnardia/v0.1.0/examples/deal-request.json)
and run `uvx barnardia rerank --input deal-request.json`.

To call a loaded model, pass a saved head, an encoder snapshot, and a request
such as [local-deal-request.json](https://raw.githubusercontent.com/tkhshtsh0917/barnardia/v0.1.0/examples/local-deal-request.json).

```sh
uvx --from 'barnardia[training]' barnardia rerank --head head.pt --encoder ./encoder \
  --input local-deal-request.json
```

A local scheduled request returns IDs, provenance and completion status.
Local scoring of a plain query/candidates object retains the historical
per-document score output. A Python application can supply its own
`WindowReranker(rank_window)`. The callable takes a query and an ordered
list of `(id, text)` pairs and returns a full permutation of the IDs.
Python applications receive the original exception if the callback raises.
In-memory callbacks run synchronously for each window. The HTTP runtime
also supports parallel preliminary windows, provider budgets, and replay.
Provider budgets apply to HTTP requests. The local example contains the
fields accepted by the in-memory scheduler.

## Rank with a local cross-encoder

Starting with Barnardia 0.2.0, supply a local Transformers
sequence-classification snapshot that returns one
logit per query–document pair. The model runs on CPU by default. Pass
`--device mps` or `--device cuda` for a supported accelerator.

```sh
uvx --from 'barnardia[training]' barnardia rerank --cross-encoder ./xsmall \
  --query 'Which fruit is citrus?' \
  --candidate 'An orange is a citrus fruit.' --candidate 'An apple is a pome.' --top-k 1
```

For two-stage ranking, pass both `--final-model ./310m` and `--shortlist 32`.
The first model scores every candidate and the second rescores the shortlist.
The remaining candidates follow in first-stage order. Ties retain the original
input order at each stage. When the entire pool fits the shortlist, only the
final model scores it.

With `--input` or stdin, pass `query`, `candidates` with unique string IDs and
text, and optionally `top_k`. The command returns all candidates by default.
The result reports `Direct` provenance for each returned ID. This backend
scores up to 1,000 candidates per request and uses the full pool directly.
For each query–document pair, Barnardia uses the input limit saved by
`train export-cross --training`, or defaults to 256 tokens for other snapshots.
The limit includes special tokens and is capped by the tokenizer and model.
The snapshot must include all inference weights. Schedule fields apply to the
window-based backends.

Pass the same model options to `barnardia serve` to load the snapshots at
startup, or to `barnardia bench --kind local` to benchmark end-to-end ranking
on a judged panel. For direct cross-encoder benchmarks, up to five queries
warm up the model before timing begins. The server defaults to up to ten
results per request, and the benchmark measures the top ten.

### Compare finalists with a set head

Use `--set-head` to apply a trained residual attention head or a
[sufficiency projection](training.md#fuse-answer-sufficiency-with-relevance) to **one panel of
1–16 candidates**. For larger pools, select up to 16 finalists first. The
head only changes the final stage. Reducing `top_k` alone does not limit
the number of candidates scored.

```sh
barnardia rerank --cross-encoder ./small --final-model ./large \
  --shortlist 16 --set-head ./attention.pt --input request.json
```

The same option works with `serve`, `bench --kind local`, and
`bench --kind cross` (use `--model` for the first snapshot in the latter).
Both benchmarks record `set_head_sha256`. For Rust schedules, start
`python -m barnardia.serve.cross_encoder --model ./large --set-head ./attention.pt`
and point the client at `http://127.0.0.1:18087/v1`. Keep each window within
16 candidates. Each window has its own context, so scores across windows
are not calibrated. A complete permutation says nothing about whether the
documents answer every part of the query.

This experimental format requires a trusted, separately trained checkpoint.
No weights ship with the package. The last model must expose a linear
`classifier` with one output per pair. Use the exact local snapshot and
effective pair token limit used during training. The attention head takes the vector
entering the classifier concatenated with the raw logit, attends across
candidates on CPU, and adds a residual to each logit. To package a trained
`barnardia.rerank.set_head.SetHead(hidden_size)` instance:

```python
import torch
from barnardia.rerank.set_head import FORMAT
from barnardia.train.encoders.embedding.snapshot import snapshot_digest

torch.save(
    {
        "format": FORMAT,
        "model_sha256": snapshot_digest("./large"),
        "max_length": 256,  # Replace with the effective training limit.
        "state_dict": trained_head.state_dict(),
    },
    "attention.pt",
)
```

## Serve a backend

```sh
uvx barnardia serve --port 8090
uvx --from 'barnardia[grpc]' barnardia serve grpc --port 50051
uvx --from 'barnardia[mcp]' barnardia serve mcp
```

HTTP and gRPC bind to loopback by default. Set the upstream endpoint and
model as for `rerank`, or use `--head` and `--encoder` with the `training` extra
to load the model once. The server owns the schedule. Select it at startup
with e.g. `--schedule deal --window-size 20 --quota 4`. The default is
sliding with width 20 and stride 10.

With fixed Deal, up to one window of candidates is reranked together. For a
larger pool, the number of hands is the candidate count divided by the window
size, rounded up. Each hand forwards the smaller of its size and the quota.
The total finalists must be at least `top_k` and at most `window_size`. For
example, with width 20, quota 4 and `top_k=10`, 41–100 candidates can be dealt.
With 21–40 candidates there are only eight finalists. With 101 candidates
there are 24 finalists, which exceed the final window. Use sliding windows
when serving varying candidate counts with one fixed configuration.

| Transport | Operation |
| --- | --- |
| HTTP (default) | Send JSON to `POST /v1/rerank`. Default port 8000. |
| gRPC | Call `/barnardia.v1.Reranker/Rerank` with protobuf Struct request and response. The wheel includes `barnardia/serve/rerank.proto`. |
| MCP | Launch as a stdio subprocess. Initialize the session, then call the `rerank` tool with the same fields. |

```sh
curl http://127.0.0.1:8090/v1/rerank -H 'Content-Type: application/json' \
  -d '{"query":"What is citrus?","candidates":[{"id":"a","text":"Orange"},{"id":"b","text":"Apple"}],"top_k":1}'
```

HTTP requires one Content-Length and up to 4 MiB of UTF-8 JSON
without a byte order mark (BOM). Use unique keys, finite numbers and valid
Unicode throughout the request. Truncation, invalid JSON, unpaired surrogates,
duplicate or unparseable lengths and transfer encoding return 400 before
scoring. A missing length or a parsed length over the limit returns 413.
A body read timeout returns 408. The local listener omits request logs.

Each transport accepts a query, one to 1,000 candidates with unique nonempty
string IDs and texts, and optional `top_k` (default up to ten). Candidate
objects can include additional JSON metadata on all three transports.
Inspect `complete` and `reason` when consuming the returned ranking. HTTP and
gRPC report local model execution failures as internal errors. HTTP and gRPC
are plaintext local listeners. External deployments need their own access
control and TLS boundary.

## Train and benchmark

### Import external rankings

Use the experimental Python helper with the base installation. The wheel
omits the example scripts. With Barnardia 0.27.0 installed, download
`barnardia-0.27.0.tar.gz` from the [PyPI files page](https://pypi.org/project/barnardia/0.27.0/#files)
into an empty directory. Extract both matching recipes there.
If this guide is ahead of PyPI, use the commands and examples from the
source archive for your installed release until the new files are available.

```sh
tar -xzf barnardia-0.27.0.tar.gz barnardia-0.27.0/examples/external_rankings.py barnardia-0.27.0/examples/benchmark_table.py
cd barnardia-0.27.0/examples
```

Run
[the example](https://github.com/tkhshtsh0917/barnardia/blob/v0.27.0/examples/external_rankings.py)
in this directory, then compare its two reports.

```sh
python external_rankings.py
barnardia bench --kind compare --baseline before.json --candidate after.json --cutoff 2 questions.jsonl
```

To import your own predictions, record the SHA-256 of the exact panel bytes
when scoring. Recomputing it only at import time cannot detect a changed input.

```python
from pathlib import Path

from barnardia.bench.external import write_external_report

write_external_report(
    Path("questions.jsonl"),
    [{"id": 1, "ids": ["b", "a"], "complete": True, "seconds": 0.032}],
    Path("external.json"),
    panel_sha256=digest_from_scoring,
    model="support-ranker",
    revision="2026-01",
    preprocessing="query and document, truncate document first",
    max_tokens=512,
    timing_scope="warm request including tokenization",
)
```

Supply one row per question, in any order. Use UTF-8 string or integer IDs.
The integer `1` and the string `"1"` are distinct. Choose one format for the run.

- **Rankings.** Send ordered `ids` and a boolean `complete`. Successful top lists
  must cover the comparison cutoff. For partial failures use `"complete": false`
  and include a nonempty `reason` such as `"timeout"`. An empty list is allowed
  for failures. Metrics use only returned IDs and retain failed questions.
- **Scores.** Replace `ids` and `complete` with
  `"scores": [{"id": "b", "score": 0.9}, {"id": "a", "score": 0.1}]`.
  Provide a finite score for every candidate. Higher scores rank first.
  Ties follow panel order. Convert distances to a higher-is-better score first.

Set `max_tokens=None` for an unknown or inapplicable limit. Record the exact
truncation policy in `preprocessing`. Omit both `timing_scope` and all `seconds`
for untimed runs. Their comparison summary has `latency_ms: null`. For timed
runs supply elapsed seconds on every row, including failures. Only compare
latency across equivalent scopes. The helper checks IDs and the panel digest,
but cannot verify the reported model revision or measurement conditions.
Use a fresh output path. Keep reports private if identifiers or reasons are sensitive.

### Compare several runs against one baseline

Use [benchmark_table.py](https://github.com/tkhshtsh0917/barnardia/blob/v0.27.0/examples/benchmark_table.py)
with Barnardia 0.27.0 and the base installation. The example reuses the
paired comparison implementation. It reads local files and makes no model calls.
Keep the recipe and package versions together because the example imports internal helpers.

Run the [external rankings example](#import-external-rankings) first. In the
same directory, save this list as `runs.json`. The first run is the baseline.
Append more objects to compare other systems. Paths are relative to the list.

```json
[
  {"name": "original", "report": "before.json"},
  {"name": "fruit", "report": "after.json"}
]
```

```sh
python benchmark_table.py questions.jsonl runs.json --cutoff 2
python benchmark_table.py questions.jsonl runs.json --cutoff 2 --json
```

Expect one win for fruit and no latency measurements. For multi-score reports
add `"method": "score"` with the score field to use. Both comparison recipes accept
`"method": ""` to select a legacy score field named by the empty string.
An embedding report
times all score columns together. Selecting one column changes the ranking
but keeps the elapsed time for computing all columns.
For a truncated cascade
add `"first": "first-stage.json"` to supply its matching standalone report.
The [same validation rules](#compare-saved-benchmark-reports) apply.

- Each mean shows its question count. A dash means unavailable. W/T/L counts
  paired nDCG wins, ties and losses. Questions without a known positive stay
  in completion counts and have no nDCG. Incomplete results contribute the
  IDs actually returned, including an empty list for a failed query. Inspect
  completion counts alongside the metrics. The 95% interval is per comparison
  and does not adjust for multiple comparisons.
- Compare shortlist recall (`kept`) with losses from screening, choosing the
  final set and ordering it. On fully judged rows with a known shortlist at
  least as deep as the cutoff, these losses sum to one minus nDCG. Check
  denominators before comparing averages.
- JSON includes the paired interval, losses of at least 0.25 nDCG, MRR,
  recall, failure counts by reason, report fingerprints and available token
  usage. The loss threshold uses the same absolute tolerance (1e-12) as
  W/T/L. Use UTF-8 stdout to avoid encoding errors.
- The JSON `source` retains available local model identifiers (`model_id`,
  `cross_encoder`, `final_model_id`, `final_model`). If `model` is absent or
  null, it defaults to `cross_encoder` or `model_id`.
  Missing legacy reasons are null. Treat reports as private because
  failure messages and metadata can include sensitive text.
- Pair counts measure work. They cannot establish cost in dollars or FLOPs.
  Check timing scope, hardware, warmup, padding and model revisions before
  interpreting latency. The table does not infer speedups.

### Compare saved benchmark reports

Run two benchmarks on the same JSONL panel, then compare their saved reports.
The comparison runs offline and uses the standard installation.

```shell
python examples/benchmark_compare.py sample
uvx barnardia bench --kind compare --baseline sample/baseline.json \
  --candidate sample/candidate.json sample/questions.jsonl --output sample/comparison.json
```

Run the first command from the repository checkout to create the synthetic
reports. The candidate wins the one question in this example. For a real
comparison, use a frozen panel and the reports from your own runs.

Use a new path for `--output`. The command writes the complete report
before linking it into place and never overwrites an existing file.
If temporary directory cleanup fails after publication, the command exits
successfully and warns when stderr is available. Cleanup preserves the
published file's permissions. If a staging directory remains, remove only
the temporary link and directory. Editing the linked file changes the report.
If the destination already exists, the command exits with status 2 even
when stderr is unavailable.
On filesystems without hard links, omit `--output` to print JSON to stdout.
For non-UTF-8 stdout encodings, the command uses JSON Unicode escapes to
preserve identifiers and text. Parse the JSON before copying an ID into
a judgment file. If the escaped report still cannot round-trip through
the stdout encoding, the command exits with status 2 before printing it.
Use `--output` to write UTF-8 regardless of the terminal encoding.

Set each candidate's `gain` to the JSON integer `0` or `1`, or use `null`
for an unjudged candidate. Panel validation rejects booleans and floats,
including `0.0` and `1.0`. Use unique field names in every JSON object, including
nested objects. The comparison checks the panel, both benchmark reports,
first-stage reports, supplemental judgments, and paired review labels.
If you convert an older panel, regenerate its reports because changing
the panel bytes changes the fingerprint.

The reports must match the panel fingerprint and question order. Each report,
including a legacy report without a `kind`, must use one format throughout.
Use either `result` in every row or `scores` in every row. Mixing the two
within a row or between rows is rejected. The baseline and candidate may
use different formats.

Full-score reports must also match candidate order. A score column
inferred from the first row must be present under the same name in every
row, even if the legacy name is empty. Use `--baseline-method` or
`--candidate-method` to select a score field when a report contains multiple
methods. Set `--cutoff` to the same depth or a smaller depth when comparing
truncated ranked results. Standard scheduled benchmarks request up to 10
results, including when an execution falls back. The default cutoff is 10.
The output records each report's SHA-256 and the score field used.

The output includes nDCG, MRR, recall of known positives, hit rate, and the
fraction of returned results with judgments. An incomplete response is
measured using the ranking actually returned and is counted separately from
complete responses. Questions with zero judged positives have no ranking
score and are excluded from the paired nDCG estimate.

For a cascade with full scores, the comparison can recover the shortlist
from its ordered scores. For truncated local cascade results, supply a
standalone cross-encoder score report with `--baseline-first` or
`--candidate-first`. A matching snapshot SHA-256 and device allow the
comparison to reconstruct an unseen portion of the shortlist. A legacy
report without a snapshot hash can still be checked by model name and
device. The output records this weaker check, and shortlist metrics are
available only if the cascade itself recorded the entire shortlist.
For incomplete results, comparison still checks the supplied first-stage
IDs and scores, including in legacy reports. It skips shortlist metrics
and allows the returned fallback to contain other candidates.

With binary judgments for every candidate and a
shortlist at least as large as the cutoff, the comparison splits the nDCG
shortfall into loss at the first stage, choice of the top results, and order
within those results. The summary also includes question-level wins, ties
and losses, a paired bootstrap interval, and the original timing metadata.
Latency comparisons are meaningful for runs measured under the same conditions.
Token usage, when present, is a lower bound with explicit unknown counts.

#### Inspect first-result changes

Add `--diagnostics` to the comparison command to see which questions need
review. The default report stays unchanged. Each row gains a `diagnostics`
object with the first document ID and binary gain on each side, a
`first_changed` flag, and `ndcg_delta` (candidate minus baseline, or
`null` when undefined). The diagnostics include IDs without copying document text from the panel.
The report retains input metadata, so review it before sharing.

The summary counts `first_outcomes` across all questions. A win changes
the first gain from 0 to 1, a loss from 1 to 0, and a tie keeps the same
known gain, even if the ID changes. A missing first result on either side
takes precedence over an unjudged first result. Two missing results count
as missing and unchanged. Incomplete responses use the results actually
returned. Check the completion flags before interpreting a difference.

Review `unjudged_ids` before attributing a change to ranking quality. It
lists each unlabeled document in either top list once, up to the cutoff
on each side, in baseline then candidate order. This list can be empty
even when judgments outside the cutoff are missing. The existing loss
breakdown still requires complete judgments across the panel for that query.

#### Compare the documents that entered or left the result set

Use the two reports from the external rankings example with a cutoff of one.

```sh
barnardia bench --kind compare --baseline before.json --candidate after.json --cutoff 1 --membership questions.jsonl
```

The example replaces a negative document with a positive one. In each row,
`membership.top_k` gives the two sizes, the number in common, Jaccard similarity
(intersection size divided by union size), and the IDs and counts of positive,
negative and unjudged documents removed or added. IDs follow panel order.
A permutation of the same results has similarity 1. An empty union has
undefined similarity. Use `--diagnostics` alongside this flag to inspect the
first result. Document text is not added. IDs and existing report metadata
can still be sensitive.

The summary gives question means for overlap and totals for changes.
`queries` counts available pairs and `jaccard_queries` excludes undefined
values. Incomplete results are excluded here even if they returned enough
IDs. `short_queries` counts pairs returning fewer than the cutoff or panel
size, whichever is smaller, on either side. These can also be incomplete.
Only reports that pass the existing input checks reach these counts.
A legacy report without `kind` must supply enough IDs even for an incomplete
result. Local and endpoint reports can include shorter incomplete results
within their supported cutoff.

`membership.shortlist` compares the entire first-stage sets only when both
completed cascades have matching snapshot hashes with their respective
standalone scores supplied via `--baseline-first` and `--candidate-first`.
When a panel fits within a cascade's shortlist, that cascade skips first-stage
scoring and passes the entire panel through. If both sides do this, similarity
is 1 by construction. These rows still contribute to the verified mean.

Rows without both verified sets have `null` here and count toward `unavailable`. A final
ranking alone does not establish who qualified. For a callback example,
run `python examples/deal_membership.py` from the unpacked source distribution.
The example captures the input of a fixed Deal final before ranking it.
Use the comparison flag separately from `--review-only`.

#### Inspect truncation of the first result

Run a cross-encoder benchmark with `--record-truncation` to record
how much of each winning pair reached the model. Use a deterministic fast
tokenizer with BPE dropout disabled and a model without a set head. In a cascade, these counts describe the
final model only.

```sh
barnardia bench --kind cross --model ./model --record-truncation --output before panel.jsonl
barnardia bench --kind cross --model ./updated --record-truncation --output after panel.jsonl
barnardia bench --kind compare --baseline before/panel.json --candidate after/panel.json \
  --truncation --diagnostics panel.jsonl
```

Each recorded row includes `first_input` with the winning document ID
and two arrays, `query` and `document`. Each array contains the original
token count followed by the retained count, excluding padding and added
special tokens. Barnardia re-tokenizes the pair after timing. This adds
no model calls and stores no additional text.

With `--truncation`, comparison rows identify which part was shortened
on each side (`query`, `document`, `both`, or `neither`). Missing records,
including earlier reports, appear as `unknown`. The summary groups query
counts and first-result ID changes by these two states. A missing
winner on just one side counts as a change. Use `--diagnostics` to
check the gains. The winning documents may differ, so these counts do
not establish that truncation caused a change.

#### Find room to improve the first result

Use `--headroom` alone or with `--diagnostics` to check whether reordering
the returned documents could replace a negative first result with a
positive one. Each side uses its own returned prefix up to `--cutoff`.
This requires no additional model calls.

| Gains in order | Lower | Upper |
| --- | --- | --- |
| 0, 1 | 1 | 1 |
| 0, null | 0 | 1 |
| null, 1 | 0 | 1 |
| 1, 1 | 0 | 0 |
| null | 0 | 0 |

Each row has a `headroom` object with `baseline` and `candidate` details.
In each row, `headroom.baseline.known_positives` counts positives in the
returned prefix, while `baseline.known_positives` counts them across the
whole panel for that question. The same distinction applies to the candidate.
The first known positive rank is one-based or null. When none is known,
the unjudged count before that rank covers the whole prefix.
`positive_below_first` can be true even when the first result is positive.

The summary counts queries. `can_improve_lower` counts definite opportunities
and `can_improve_upper` includes possible ones under missing judgments.
These are bounds on opportunities, not predicted model gains. A gain of
1 means a sufficient answer only if the panel was judged for sufficiency.
`below_cutoff` includes empty lists and can include complete responses.
Missing positions never supply a hypothetical alternative. Inspect the
existing completion flags separately.

#### Choose the next judgment

For each method, read the row's `status` and `next_judgment_rank` under
`headroom`. The rank is one-based in that method's returned order. The
summary's `unresolved` count is the gap between the upper and lower bounds.

| Observed gains | Status | Next rank |
|---|---|---|
| empty | `empty` | null |
| 1, null | `first_positive` | null |
| null, 0 | `no_alternative` | null |
| 0, null, 1 | `can_promote` | null |
| null, 1 | `unresolved` | 1 |
| 0, null, null | `unresolved` | 2 |

For example, start with three unjudged results and inspect the first.
If it is positive, stop. Otherwise, inspect the second and continue only
if it is negative. A single result has no alternative even when unjudged.
A null next rank settles only whether promotion could improve the first
result within the cutoff. It does not imply complete judgments for nDCG.

Record the decision against the document ID. If the reviewer cannot decide,
keep the gain null and flag the case for adjudication. Use separate judgments
for source identity, evidence sufficiency and answer quality. Rankings alone
cannot identify extraction or generation failures.

#### Add judgments without rerunning the rankers

Keep the panel and both reports unchanged. To identify the next document,
start with an empty list in `judgments.json`. Copy the original panel's
`panel_sha256` from the comparison report.

```json
{
  "panel_sha256": "<original panel SHA-256>",
  "criterion": "gain",
  "judgments": []
}
```

```sh
barnardia bench --kind compare --baseline before.json --candidate after.json \
  --cutoff 3 --headroom --judgments judgments.json panel.jsonl
```

This example reviews the top three. Match the cutoff and score fields used to
collect judgments. Omitting `--cutoff` selects the default of 10, which can
change the next suggested document or exceed the depth of a saved report.

Each side now includes `next_judgment_id` next to the suggested rank.
For example, if query `"q"` has a newly judged positive document `42`, add
`{"query_id":"q","document_id":42,"gain":1}` to the list and repeat the
command. Pass `--judgments` once with all previous additions in the same
file. Repeating the option is an error. One entry applies to both rankings,
even at different positions. Omit undecided cases.

- Use string or integer IDs and preserve their types. Each pair can fill one
  original null with integer 0 or 1. Duplicates and overwrites are errors.
- The criterion must match every panel row's `gain_criterion` (default
  `"gain"`). Keep the meaning of the original gains. For a different task,
  create a separate panel and matching reports.
- All gain-based comparisons use the supplemented labels. The report keeps
  the original panel fingerprint and records the input file digest, applied
  count and ordered gain matrix digest under `judgments`. Compare that last
  digest together with the original panel hash.
- Paired review uses separate labels and cannot be combined with this option.
  Editing the panel itself still requires matching reports.

For a text panel, use the [blind annotation workflow](training.md#collect-single-document-judgments)
to deduplicate review tasks across both rankings and prepare cumulative judgments.

### Train and produce reports

```sh
uvx --from 'barnardia[training]' barnardia train --features ./features --output ./heads
uvx --from 'barnardia[training]' barnardia bench --kind local --head ./heads/listwise-attention-42.pt \
  --encoder ./encoder --schedule deal --window-size 20 --quota 4 --output ./scores test.jsonl
uvx barnardia bench --kind endpoint --schedule deal --window-size 20 --quota 4 --output ./endpoint-scores test.jsonl
```

`prepare` creates the feature directory. `train` uses the validation split
to select heads and saves checkpoints and test metrics.
[Panel format and training recipes](training.md)

The `endpoint` and `local` benchmarks time each full request after backend
construction. Endpoint and embedding-head modes start timing at the first
query. Local cross-encoder mode warms up first. These modes report complete-query count, mean nDCG@10 over queries with
a judged positive, and query latency (median and nearest-rank p95).
Fallback rankings enter the quality calculation. For binary panels an
unjudged document contributes zero gain. Each panel output records the
input hash, schedule, per-query result, and timing. Choose a Deal quota
that can supply the requested top ten.

`bench --kind embedding` and `--kind cross` score local models on the
entire panel after warm-up. The embedding measurement includes cosine and
all requested heads together. These two modes preserve source candidate IDs
in the benchmark artifact, including numeric IDs. Scheduled endpoint and
local modes use string IDs for ranking requests. Use identical panels, model
snapshots, and timing modes for comparisons. The existing `evaluate` command continues
to produce its original score files.

## Stop selecting when evidence is missing

After reranking, supply one row of support estimates per question or intent.
Columns refer to the same ordered candidates in every row. These estimates
must be in [0, 1]. Calibrate them on separate data including unanswerable
questions. Raw ranking logits and ordinal positions are unsuitable.

```python
from barnardia.evidence.coverage import select_evidence

result = select_evidence([[0.95, 0.14], [0.10, 0.35]], limit=5, threshold=0.6)
assert result.indices == (0,)
assert result.missing == (1,)
```

Each step maximizes the sum of qualifying scores for uncovered intents.
One passage may cover several intents. The selector stops at the limit or
when no passage adds coverage. Missing indices can trigger another retrieval
or an explicit abstention. The estimates come from the caller. This helper
does not validate facts or change the default reranking CLI.

## Reuse preliminary scores in a local cascade

Add `--first-weight 0.25` to a local `--cross-encoder` command with
`--final-model` and `--shortlist 32`. Use the same flags with `rerank`,
`serve`, and `bench --kind local`. For `bench --kind cross`, specify
the first model with `--model`. Save these arguments alongside both snapshot
digests to reproduce a run.

Only finalists are blended. Each stage is centered and divided by its
population standard deviation on those finalists. A constant stage contributes
zero. A weight of 0.25 gives the preliminary scores 25% and the final scores
75%. The tail keeps its first-stage order. The default of zero preserves the
original final ranking. When the input fits in the shortlist, only the final
model runs. No additional model calls are made. Choose the weight on held-out
development data before comparing runs.

## Use retrieval order during shortlisting

For the same local cascades, try `--retrieval-weight 0.25` **only when
candidates arrive in best-first retrieval order**. The selection score is
`first_logit - weight * log2(one_based_input_rank)`. It determines both
shortlist membership and tail order. Finalists retain their relative input
order for the final model. Any `--first-weight` blend uses the original
logits. Both weights default to zero.

Tune this finite, nonnegative coefficient for each retriever and logit scale.
Leave it at zero for shuffled inputs or unranked pools. If every document
fits in the shortlist, the preliminary stage is skipped. Window schedules
cannot be combined with a local cascade.

To reconsider candidates near the cutoff, add
`--shortlist 10 --retrieval-weight 0.25 --boundary 8,16,0.5,0.1` to a
two-model cascade with retrieval-ordered inputs. The four boundary fields
are the number of protected candidates, the depth to reconsider, a new
retrieval weight and a bonus for candidates already inside the shortlist.

This example keeps the first eight finalists and fills two slots from
preliminary ranks 9–16. Within that range the score is the original
logit minus 0.5 times the log2 of the input rank, plus 0.1 for the
original ninth and tenth candidates. Ties keep the preliminary order.
The reordered range also determines the order of the unselected tail
within that range. Protected candidates still compete in the final stage.

Use nonnegative finite weights and bonuses. Choose
`0 <= protected < shortlist < depth`. The depth is capped at the input
size. This option reuses the first-stage scores. It adds no model calls.
The default leaves the original shortlist unchanged. Calibrate the
parameters on held-out queries before enabling this option in
`rerank`, `serve http` or local cascade benchmarks. Keep the boundary
metadata when comparing reports against a first-stage score file.

Within a single local cross-encoder query, exact duplicate texts share the
first occurrence's logit before score blending. The ordinary set head also
keeps duplicates in its input and ties their output scores. This prevents
numerical noise from splitting identical texts. Anchored heads retain their
explicit ordinal positions. No tolerance is applied to different texts.

### Review changed first results

Use the same frozen panel, reports and method flags for both calls. Each export
randomizes sides and rows independently of the bootstrap seed. Keep the original
keys and label order. Do not mix exports. The keys let the scorer recover the
displayed order without sending a private mapping to the reviewer.

```sh
barnardia bench --kind compare panel.jsonl --baseline a.json --candidate b.json --cutoff 1 --review-only --output pairs.json
barnardia bench --kind compare panel.jsonl --baseline a.json --candidate b.json --cutoff 1 --review-labels labels.json
```

Only give reviewers the first output. It contains the query and two panel texts in shuffled order,
without method names, gains or document IDs. Treat this file as sensitive. On POSIX, `--output` requests
mode `0600` for the manifest. It does not strip inherited access control lists (ACLs).
Use a private directory without inherited grants and protect redirected stdout yourself.
Panel text must match
what you want to judge. The tool cannot recover truncated inputs from scores. Both reports must
return a first document for every query. Identical first texts count as zero change even across IDs.

Return a JSON array with one object per pair, for example
`[{"key":"<copy the key>","labels":["Y","P"]}]`. Use Y for sufficient, P for partial,
N for incorrect and U for unknown. Follow the displayed order. The review section reports
candidate minus baseline Hit@1 over **all** questions, counting only Y, with worst/best bounds
for U and a paired query bootstrap interval. The interval assumes independent queries.
Absolute hit rates require judging unchanged inputs too.

## Compare reader evidence

Run [evidence_compare.py](https://github.com/tkhshtsh0917/barnardia/blob/v0.27.0/examples/evidence_compare.py)
offline with the base installation. Use the examples from the matching source
archive. The wheel supplies the library. In a fresh directory, run

```sh
tar -xzf barnardia-0.27.0.tar.gz barnardia-0.27.0/examples/external_rankings.py barnardia-0.27.0/examples/evidence_compare.py barnardia-0.27.0/examples/evidence.json
cd barnardia-0.27.0/examples
python -I external_rankings.py
python -I evidence_compare.py questions.jsonl evidence.json
```

Both synthetic readers answer "Lemon [1]". Both see the answer. Only the
second cites the right document. Expect grounded rates of 0 and 1.
The recipe makes no model calls. It uses the same ranking reader and
nDCG calculation as `bench --kind compare`.

### Record an evaluation

Use `evidence.json` as a template. Keep these files private. They contain
reader outputs and potentially sensitive labels. Load only trusted local
manifests since they specify report paths.

1. Freeze the original panel, including source text and version-specific IDs.
   The query and every candidate's text must be nonblank, including candidates
   outside the displayed results. Use the panel's raw SHA-256 in `panel_sha256`. Changing the source revision requires
   a new ID or panel. Record reader revision, generation parameters, timing scope,
   input budget and ranking cutoff in shared `settings`.
2. Add one label per question in panel order. Give each required claim a name.
   Omit inapplicable claims. An empty requirements array marks an unanswerable
   question. A required claim with no alternatives marks missing evidence for
   an answerable question. Each alternative is a nonempty list of spans that
   must all be present. For example, `[[A, B], [C]]` accepts A together with B,
   or C alone. Use integer or string IDs exactly as in the panel. Offsets are
   half-open Unicode code point ranges into the original text.
3. Give each run a unique name, report path relative to the manifest, raw
   report SHA-256 and score method (null for ranked reports). List one reader
   row per panel question in order. Record one excerpt per displayed source
   from the first cutoff results, in display order. Hash the exact UTF-8 prompt
   with SHA-256. Join instruction, query and one line per excerpt with LF, no
   trailing separator. Each excerpt starts with its one-based number in brackets
   and one space, followed by the literal slice. Record actual input tokens
   including chat overhead and elapsed seconds. The recipe checks the reported
   count against the budget. It cannot verify tokenization or timing.
4. Supply an adjudicated status. For `answered`, record every required claim's
   content correctness, support judgment and cited display numbers. Mark an
   omitted requirement incorrect with no citations. The keys of `claims` must
   match the required names exactly. For unanswerable questions use null claims.
   Use `abstained`, `unjudged` or `failed` with null claims for other outcomes.
   Record an explicit refusal as `abstained` with the reader's nonblank text.
   Record an empty or whitespace-only response as `failed` with a null answer.
   Keep actual excerpts and token usage for a dispatched request. For a failure before dispatch, use
   empty excerpts, zero sent tokens and the hash of instruction and query
   joined by LF. The recipe trusts these judgments and
   the supplied mapping from answer text to citations. It does not infer them.
5. At recording time compute each `record_sha256` with the example's
   `fingerprint(spec, run, label, row)`. It binds the settings, method, ranking
   digest, panel digest, question label, display and votes. Preserve the originals.
   Hashes detect accidental mismatches and cannot authenticate a modified record.

### Judge additional assertions

Suppose the reader answers "Lemon [1]. It was grown in Italy." The cited
excerpt identifies the fruit but says nothing about its origin. Keep the
required `fruit` vote correct and supported. Set the row's optional boolean
`unsupported_extra_claims` to `true` before computing its fingerprint.
These are the relevant fields of that row:

```json
{
  "answer": "Lemon [1]. It was grown in Italy.",
  "claims": {"fruit": {"correct": true, "supported": true, "citations": [1]}},
  "unsupported_extra_claims": true
}
```

Use this flag only for answered, answerable questions. It defaults to
`false` for existing records. A true flag preserves the score for required
content, counts one citation failure and prevents grounded success. If
the extra assertion has yet to be judged, use `unjudged` with null claims
and omit the flag.

### Read the results

All requirements need a displayed proof for `covered`. A grounded success also
requires a complete ranking, a correct answer and affirmative support with a
complete proof among the citations for each claim. Repeated or out-of-range
references fail support. Extra valid references are allowed. The denominator
includes all answerable questions, including failures and unjudged rows.
An empty denominator yields JSON null. `missing_requirements` lists zero-based
requirement indices in panel order. No query, source text or answer is printed
in the summary. `citation_failures` counts answered, answerable questions with
any support failure. `unsupported_answers` counts answers on unanswerable
questions. nDCG uses the ranking before excerpt selection and excludes rows
without known positives. Compare coverage and grounded success separately.
