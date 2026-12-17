# Reranking schedules

[Documentation home](index.md)

## Fixed and hierarchical Deal

The Rust core provides a deterministic, fixed-quota DealRank-style schedule.
It creates round-robin preliminary windows and validates each complete permutation
before constructing a final window. If ranking fails, it returns the retrieval-order
prefix with an explicit incomplete status and per-item provenance.

The [quickstart](index.md#quickstart) runs a deterministic fake ranker that
preserves each window's input order. For a multi-window example, download
[`fake-request.json`](https://raw.githubusercontent.com/tkhshtsh0917/barnardia/v0.1.0/examples/fake-request.json)
and run the command from the directory containing the file.

```sh
uvx barnardia fake < fake-request.json
```

Input is a JSON object containing `candidates`, `window_size`, `quota`, and
`top_k`. Candidates are in retrieval order and have unique nonempty IDs and text.
The output is JSON with ranked IDs, provenance, completion status, and failure
reason. Plans whose finalists exceed the window size or cannot satisfy top-k
are rejected. When the pool exceeds `window_size`, let
`hands = ceil(candidate_count / window_size)`. Each balanced hand contributes
`min(quota, hand_size)` finalists. The sum must be between `top_k` and
`window_size`, inclusive. A pool that fits in one window is ranked directly.
The optional `partition` field selects `dealt` (default),
`contiguous`, or `random` balanced hands. Random assignment accepts a `seed`
(default 0) and preserves retrieval order within each hand. Record the seed
and partition for replay. The window size is a document count; model context limits require
a provider-specific check.

Finalists are presented by their position within each hand, breaking ties by
original retrieval order (`final_order: "by_place"`). For traces made before
this ordering was introduced, use `final_order: "by_hand"` to replay the older
hand-grouped final window. The presentation order can affect model output.

For larger pools, `schedule: "hierarchical_deal"` performs up to two dealt
filtering rounds followed by a final window. `quota` controls the first round;
`second_quota` is optional and defaults to the window size divided by the
number of second-round hands. Survivors are restored to retrieval order before
each re-deal and the final window. The implementation currently supports dealt
partitioning only and rejects plans that cannot fit the final window or return
the requested top-k. For 1,000 candidates with `window_size: 20` and
`quota: 2`, it plans 50, 5, then 1 window. A failed round returns an incomplete
retrieval-order fallback; calls not started after a failure are recorded as
unsent. Hierarchical rounds require complete permutations even when
`best_effort` is enabled.

The scheduler follows the round-robin dealing described in
[DealRank](https://arxiv.org/abs/2611.22392). The command's fake backend does
not call a model.
## Sliding windows

Set `schedule` to `top_window` to rank only the first `window_size` candidates
in a single call. The requested `top_k`, after limiting it to the pool size,
must fit in that window. The full candidate pool is checked for duplicate IDs;
the unranked tail is not returned. This baseline does not require `quota`.

Set `schedule` to `sliding` and supply a positive `stride` no larger than
`window_size`. The runtime reranks overlapping windows from the tail to the
head. Windows are sequential because each uses the previous result. A failed
window returns the original retrieval-order prefix with an incomplete status.
`quota` is required only for the deal schedule.
Trace and replay are available with the same options as the deal schedule.

Set `schedule` to `setwise` for a sequential winner-tournament baseline. Each
window is ranked as a complete permutation; only its first candidate advances.
Unpaired candidates get a bye. To select multiple items, the tournament is
repeated after removing each winner. This can require many calls and depends
on grouping and model consistency. It is a baseline, not an implementation
of a particular paper's optimized setwise algorithm. A failed window returns
the original retrieval-order prefix with an incomplete status.
## Preference graphs and Blitz

`preference::PreferenceGraph` aggregates pairwise edges from complete local
permutations and returns topological layers of strongly connected components.
Cycles and incomparable components remain explicit, and partial or invalid
observations do not create edges. This reference implementation is cubic in
the number of candidates. `schedule: "graph_pairwise"` compares two
incomparable candidates in the earliest unresolved layer until the requested
prefix is determined under the observed pairwise relations. Its transitive
inferences assume consistency; a complete result is not a statistical guarantee
of correctness. Windows always contain two candidates, so `window_size` must
be at least two. It is a pairwise baseline, not a BlitzRank implementation.

`schedule: "blitz"` implements a sequential tournament-graph schedule based
on [BlitzRank](https://arxiv.org/abs/2602.05448v2): it accumulates complete
window permutations, chooses unresolved SCC representatives by reach, and
stops when the current top-k are resolved under observed reachability. Ties
are deterministic in input order after ascending in- and out-reach. Conflicting
comparisons are retained as graph edges; selected items in a nontrivial SCC are
marked `BlitzRankTie` because their internal ordering is arbitrary. Repeating
any earlier set of window IDs stops as incomplete even if its order differs;
this is stricter than the reference's consecutive-repeat check and may stop
before a nondeterministic model could provide new evidence. Set `parallel_cover: true` to execute independent
full initial windows concurrently, bounded by `max_concurrency`. If a window
fails, all calls already sent in that batch remain in the trace. To replay a
parallel execution, provide the same `parallel_cover` and `max_concurrency`
settings. This implementation does not claim general parity with the reference implementation.
`complete` describes the schedule's graph condition, not a guarantee that an
LLM's judgments are correct or stable.
### Deal with a repair window

Set `repair_window_size` on a Deal request to add one comparison after a
successful final window. It contains the final top-k, the first eliminated
candidate from each preliminary hand, and then remaining finalists until the
window is full. The window must fit the top-k and all available runners-up.
The extra call shares the request deadline, call and HTTP attempt limits, and
token and cost reservations. A failed or budget-rejected repair retains the
previous final ranking with `complete: false`. The option has no extra call
when the pool fits in one window. Replay requires the same option and checks
the repair window and observation. This fixed rule is an experimental
baseline, and its relevance improvement depends on the model and candidate
pool.

With a Deal repair window, `repair_min_replacements` gates the extra call
on how many top-k members changed between the presentation order of the
finalists and the final ranking. It is a configurable heuristic. Replay
uses the same threshold. Omit it to use the fixed repair rule.

When using the Rust core, retain the preliminary observations and pass them to
`DealSchedule::finish` along with the final observation. The core rebuilds the
final window from those observations and validates the final permutation. For a
single window, pass its observation as the preliminary observation and omit the
final observation. Failed or incomplete observations return an incomplete result
with the original reason.

## Experimental local routing

On the development branch, a Python caller can use a Rust pair budget to
decide whether to rerank a fixed shortlist. This experiment requires the
training dependencies. It runs once per complete candidate set. Do not
use it as a per-window callback.

Collect first-stage scores for at least 50 candidates per query. Use
the same candidate count throughout. On training queries, evaluate both
the preliminary ranking and the two-stage ranking with the same metric.
Fit the difference in utility, then calibrate a threshold on separate
development queries in arrival order.

```python
from barnardia.rerank.routing import GainModel, RoutedCascade

# scores is a floating-point tensor [queries, 100].
# Both metric tensors have shape [queries].
gain = GainModel.fit(scores, utility_at_16 - utility_without_final)
router = RoutedCascade(first, final, gain, allowance=10, shortlist=16, threshold=threshold)
for query, texts in requests:
    result = router.rank(query, texts)
    order = result.scores.argsort(descending=True, stable=True)
    print(order[:10].tolist(), result.pairs, result.credit)
```

Each scorer takes a query and a list of texts and returns a dictionary
with one finite `score` tensor of shape `[len(texts)]`. Use the same models,
truncation, shortlist and preprocessing for labeling and serving.
The skipped path returns preliminary scores. A proper shortlist returns
ordinal scores with the preliminary tail preserved. A full-width final
call returns the final model’s raw scores, including any ties. Compare ranks within
a request only.

Use one instance per sequential stream. Every validated prediction adds
10 credits in this example. A positive prediction meeting the threshold
spends 16 credits only if fully funded. Credit starts at zero, so the
first query skips refinement. A failed final call consumes its reservation.
The budget counts final-stage pairs only. It does not limit elapsed time,
tokens, money or work across independent instances. Evaluate tail latency
and compare against a fixed shortlist and random routing before adoption.

### Competing local strategies

Use `StrategyRouter` to compare several models, shortlist sizes or fusion
weights. Train each predictor on the gain of that exact configuration
over the same first stage. Use a common utility scale for every option.

```python
from barnardia.rerank.strategies import Strategy, StrategyRouter

options = [
    Strategy("short", final, 5, gain_5),
    Strategy("blend", other_final, 10, gain_blend, first_weight=0.25),
    Strategy("wide", final, 16, gain_16),
]
router = StrategyRouter(first, options, allowance=10, max_pairs=16)
decision = router.rank(query, texts)
```

The router runs all gain predictors and at most one final scorer.
Among affordable options meeting their thresholds it takes the largest
positive gain, breaking ties by smaller shortlist and then input order.
A skipped decision has `strategy=None`. Set `max_pairs=10` to exclude
larger calls even after credit accumulates. All shortlists must fit
the input, and fusion requires a shortlist smaller than the input.
A pair cap cannot enforce a time limit across models of different sizes.

### Calibrate per domain

For each domain, score the same calibration queries with every eligible
configuration. Include a known, affordable fallback. Pass the resulting
mapping from strategy name to one floating-point utility vector per
strategy to `barnardia.rerank.calibration.domain_choice` with
`fallback="baseline"`. This chooses a single strategy for the domain.

For query-dependent decisions, use
`CalibratedPolicy.fit(scores, utilities, groups, fallback="baseline")`
from the same module. Supply preliminary scores shaped like
`[queries, candidates]` and one int64 group ID per query. Keep related
queries in the same group. Use at least two independent groups and at
least 50 candidates. Call `policy.choose(scores_for_one_query)` before
executing the named strategy. Filter out unaffordable options before
calibration. This selector does not charge a budget.

The selector uses the fifth percentile of estimated gains from 256
group bootstrap fits. It prefers the fallback on ties. This heuristic
does not guarantee accuracy on unseen domains. Keep evaluation queries
separate and compare both options against the fallback.

## Combine retrieval results before scheduling

If a relevant document never reaches the reranker, try combining two ranked
ID lists from separate retrievers. Both lists must use the same IDs for
the same content. The experimental Python helper runs locally.

```python
from barnardia.rerank.fusion import fuse_rankings

ids = fuse_rankings([["a", "b"], ["c", "b"]], weights=[1, 2], k=60, limit=2)
assert ids == ["b", "c"]
```

Each list adds its weight divided by `k + rank` with ranks starting at one.
A missing ID contributes zero. Repeated IDs within a list are invalid.
Ties follow first appearance. Fetch candidate text in the resulting order.
Tune weights on development queries. Compare against the strongest single
retriever and account for embedding, indexing and search costs separately.

## Binary decision servers

Use `barnardia.decision.SystemOne` with a trusted llama.cpp server that
implements binary decisions. The client sends the full state as JSON.
Use the instructions and criteria from the served model's training contract.

```python
from barnardia.decision import SystemOne

client = SystemOne("http://127.0.0.1:8099/v1/systemone")
state = {
    "question": "開館年は？",
    "evidence": [{"number": 1, "source": "FAQ", "title": "沿革", "text": "1987年に開館。"}],
}
questions = {"sufficient": ("根拠だけで回答できますか？", "情報が不足", "すべて裏付けあり")}
score = client.predict(state, questions)["sufficient"]
```

Each tuple supplies instructions, the false criterion and the true criterion.
The server must return exactly one finite `noul` score in [0, 1] per key.
The synchronous client uses a socket timeout (30 seconds by default),
limits responses to 1 MiB and does not follow redirects or retry.
Multiple questions share the state in one HTTP request, but servers may
execute them separately. Check the model supports your task and calibrate
on held-out examples before using scores to stop retrieval.

### Stop at a sufficient prefix

Given ranked evidence records numbered from one, ask about increasingly
long prefixes. Supply a threshold calibrated for this model and task.

```python
from barnardia.decision import select_prefix


def choose(question, ranked, threshold):
    def judge(prefix):
        state = {"question": question, "evidence": list(prefix)}
        return client.predict(state, questions)["sufficient"]

    return select_prefix(ranked, [1, 3, 5], judge, threshold=threshold)
```

This example requires at least five records. Inspect `result.sufficient`
before using `ranked[:result.length]`. If no score reaches the threshold,
the result reports the last attempted length and an explicit negative
decision. Consider retrieving more evidence or abstaining. A higher
score need not imply a correct answer.

## Scored Blitz windows

`barnardia.decision.scored_blitz` runs an adaptive Rust schedule with
a Python probability callback. It implements the score-gap cycle rule
from [BlitzRank++](https://arxiv.org/abs/2612.22833v1) on Barnardia's
existing window selection policy.

```python
from barnardia.decision import scored_blitz


def rerank(documents, predict, *, max_calls):
    def score(indices):
        return predict([documents[i] for i in indices])

    return scored_blitz(len(documents), score, window_size=4, top_k=3, margin=0.1, max_calls=max_calls)


# Ten candidates with a deterministic example scorer.
documents = list(range(10))
print(rerank(documents, lambda batch: [1 / (i + 1) for i in batch], max_calls=12))  # [0, 1, 2]
```

The API accepts up to 256 candidates. This example requests three results,
so it needs at least three candidates. Its 12-call budget is specific to
the demonstration. With the same scorer and 32 candidates, the schedule
needs 13 calls. Choose a budget for your workload and handle exhaustion.

The callback receives
zero-based original positions and returns one probability per item in
window order. Equal scores preserve that order. The result is a list of
original positions. A call budget limits callback invocations, not the
number of individual decisions or the number of tokens.

For each direction the graph stores the largest observed score gap.
It rebuilds edges in decreasing strength, breaking ties by original
source and destination offsets. An edge is discarded only if every hop
of an accepted reverse path beats it by more than the margin. Remaining
cycles use the original tie policy. Use `float("inf")` as the unweighted
control. Select a finite margin on development data in the same score
scale. The example value is illustrative.

The scheduler calls the scorer sequentially. Budget exhaustion or a
stalled schedule raises `RuntimeError`. Callback failures propagate.
Existing permutation callbacks and their replay format remain unchanged.
