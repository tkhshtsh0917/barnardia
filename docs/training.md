# Reranker training

[Documentation home](index.md)

Train a residual ranking head on frozen embeddings from a local Transformers model. The same cosine
prior, dataset, and training budget are shared by independent and
candidate-attention heads. Choose either gain-normalized listwise cross entropy
or the negative log probability of optimal unordered sets. The setwise
objective marginalizes ties at the selection boundary and selects two
documents from a three-candidate training window or three from a wider window.

## Train with a local embedding model

Install Barnardia with the training extra.

```sh
python -m pip install 'barnardia[training]'
```

Use a Transformers encoder that returns a last hidden state and an attention
mask. Barnardia applies the configured pooling and L2-normalizes the
embeddings. The default recipe uses masked mean pooling, up to 96 tokens, and
no prefixes. Supply a JSON recipe with `--config` for a model with different
input formatting. For example, multilingual E5 uses:

```json
{
  "max_length": 96,
  "pooling": "mean",
  "query_prefix": "query: ",
  "document_prefix": "passage: "
}
```

Prepare train, validation, and test JSONL files in the
[frozen panel format](#score-a-frozen-candidate-panel). Each split must have a
fixed width of at least three candidates per query, complete binary
judgments (integer `0` or `1`), and a positive candidate per query. The validation and test sets
must use questions outside the training set.

```sh
barnardia prepare \
  --encoder ./snapshot --config ./encoder.json \
  --train train.jsonl --validation validation.jsonl --test test.jsonl \
  --output ./features
barnardia train --features ./features --output ./run --seeds 42
barnardia evaluate --kind embedding --model ./snapshot \
  --output ./scores test.jsonl --head ./run/listwise-attention-42.pt
head -n 1 test.jsonl | barnardia rerank --head \
  ./run/listwise-attention-42.pt --encoder ./snapshot
```

The preparation step records a digest of the local encoder and tokenizer
files and the exact preprocessing recipe. Evaluation and inference reuse the
saved recipe and verify the snapshot. You can move an unchanged snapshot to
another directory. A custom directory layout or model requiring remote code
is outside this workflow. Legacy Ruri heads continue to use their original
prefixes and saved pooling. Heads without a pooling field retain first-token
pooling during inference.

## Run the JQaRA recipe

To use the original Ruri prefixes with the generic commands, download
[`ruri.py`](https://raw.githubusercontent.com/tkhshtsh0917/barnardia/v0.1.0/examples/encoder/ruri.py).
Run `python ruri.py > ruri.json`, then run `barnardia prepare --config ruri.json`
with the input paths above.

Linux CI covers CPython 3.11 through 3.15 with PyTorch 2.15.0,
Transformers 5.24.0, and PyArrow 26.0.1. See the
[compatibility policy](compatibility.md#training-api-and-artifact-compatibility)
for the public Python API and saved formats. The encoder reads a local model snapshot. Supply JQaRA dev
and test Parquet files and the Ruri fine-tuning JQaRA subset for overlap checks.
The JQaRA recipes also skip the 24 test IDs reserved by the original pilot
evaluations (12 per pilot under deterministic hash ordering).

```sh
python -m barnardia.train.features.jqara \
  --dev /path/to/dev-00000-of-00001.parquet \
  --test /path/to/test-00000-of-00001.parquet \
  --upstream /path/to/ruri/jqara/train-00000-of-00001.parquet \
  --encoder /path/to/ruri-v3-30m-snapshot --output ./features

barnardia train --features ./features --output ./run
```

The feature directory contains train, validation, and test tensors with rows
in candidate order. Each split stores normalized query vectors `[B,D]`,
normalized document vectors `[B,M,D]`, binary judgments `[B,M]`, query IDs,
and candidate IDs. Every window needs a relevant candidate. Width may differ
across splits. Keep queries disjoint and reuse the same test candidate pools
when comparing checkpoints. Training writes one checkpoint per recipe and
seed and a JSON metrics report with retrieval order and cosine baselines.
Validation nDCG@10 selects the epoch and residual weight within each run.
New features use attention-mask-aware mean pooling and L2 normalization.
Feature metadata and trained ranking heads record their pooling method.
[Ruri pooling configuration](https://huggingface.co/cl-nagoya/ruri-v3-30m/blob/main/1_Pooling/config.json)
For comparable results with the new cosine baseline, regenerate legacy
first-token features and retrain the head. Older heads retain first-token
pooling when loaded.

Feature and cross-encoder run directories contain local model or dataset
paths required by follow-up commands. Keep those directories local.
New residual ranking heads omit the encoder path. Supply the same snapshot
with `--encoder` when ranking.

## Rank with a saved head

Download [`local-score-request.json`](https://raw.githubusercontent.com/tkhshtsh0917/barnardia/v0.1.0/examples/local-score-request.json)
to your working directory.

```sh
barnardia rerank --head ./run/setwise-independent-44.pt \
  --encoder /path/to/ruri-v3-30m-snapshot --input local-score-request.json
```

This example scores a single list and returns document IDs and scores in
descending order. See the [CLI guide](commands.md#rerank-one-candidate-list)
for a scheduled local request that returns top-k IDs and window provenance. For raw document parts,
combine title and body with a space to match the training input. Scores are
window-local for the attention head. For fixed-size selection, take the first
three IDs. Setwise evaluation tracks Recall@3 and the fraction of queries
whose selected set has the maximum achievable number of relevant documents.
The recipe uses binary relevance judgments. Measuring reader utility and
cross-document evidence coverage requires corresponding annotations.

Run the loss and model tests from the repository root with
`python -I -m pytest tests`.

## Compare on matched windows and distill a cross-encoder

The matched recipe builds 20-document windows with two relevant candidates
and six negatives from each third of the cosine-ranked negative pool. It
matches the distribution of the two positive rank bands (1–5, 6–10, 11–20)
across splits. It excludes the test IDs recorded in
`./features/query-splits.json`, which the JQaRA recipe above writes alongside
the tensors. This evaluation uses judged windows and measures ranking
conditional on that candidate construction.

```sh
python -m barnardia.train.features.matched \
  --dev /path/to/dev-00000-of-00001.parquet \
  --test /path/to/test-00000-of-00001.parquet \
  --upstream /path/to/ruri/jqara/train-00000-of-00001.parquet \
  --encoder /path/to/ruri-v3-30m-snapshot \
  --v1-splits ./features/query-splits.json --output ./matched
python -m barnardia.train.encoders.cross.teacher --features ./matched \
  --model /path/to/ruri-v3-reranker-310m-snapshot --output ./teacher
barnardia train --features ./matched --teacher ./teacher --output ./run-distilled
```

Use a local single-logit cross-encoder snapshot with all inference weights,
including the classification head. The teacher command validates the model
before scoring. The batch size, thread count, and requested token limit
must be positive. The effective token limit includes special tokens and
leaves room for both the query and the document. The command stages all three
splits and the metadata together, then moves the complete directory into place.
If scoring or the final move fails, you can retry with the same output path.

The cross-encoder scores each query and document pair from the saved manifest.
Training checks query IDs, candidate order, and score validity before creating
the run directory. If validation fails, correct the teacher scores and retry
with the same output path.
Distilled heads add a KL term against fixed, per-window standardized teacher scores
to the original supervised objective and cosine-prior regularizer. Only
training teacher scores enter the loss. At inference, use the same `rerank`
command with a `distilled-*.pt` checkpoint and the frozen embedding encoder.

To compare another embedding backbone, preserve the same judged windows and
rerun training with re-encoded features. The cross-encoder scores can be reused
because query and candidate IDs stay in the same order.

```sh
python -m barnardia.train.features.reencode --features ./matched \
  --encoder /path/to/ruri-v3-130m-snapshot --output ./matched-130m
barnardia train --features ./matched-130m \
  --teacher ./teacher --output ./run-130m
```

## Train a first-token decoder reranker

The experimental [Qwen3.5 recipe](https://github.com/tkhshtsh0917/barnardia/tree/main/examples/decoder)
fits a local MLX-LM decoder on Apple Silicon. It reads one candidate window
at a time and scores each candidate from its first-token ID logit. Use
judged JSONL panels to compare the listwise and setwise objectives, save the
selected LoRA adapters, and export scores for `bench --kind compare`.

## Fine-tune a cross-encoder on judged windows

Use the CLI with a local Transformers checkpoint configured for a single
logit per query-document pair. Provide two disjoint JSONL panels in the
[frozen panel format](#score-a-frozen-candidate-panel). Each split needs
a fixed candidate count of at least three per question, binary judgments
for every candidate, and at least one positive per question.

```sh
barnardia train cross --model ./base --train-panel train.jsonl \
  --validation-panel validation.jsonl --output ./cross-run
barnardia train export-cross --training ./cross-run --arm listwise-supervised \
  --output ./exported
barnardia bench --kind local --cross-encoder ./exported --output ./scores test.jsonl
barnardia rerank --cross-encoder ./exported < request.json
barnardia serve http --cross-encoder ./exported --port 8080
```

Install the `training` extra for these commands. The training report records
the base snapshot hash, both panel hashes, and the effective input length.
Use `--set-size` to choose a subset size smaller than the training window.
The default is 3 for windows with at least four candidates and 2 for
three-candidate windows.
Export verifies the base and saves the effective input limit for local
inference. Unexported models continue to use a default cap of 256 tokens.
Use `--model` with export if you have moved the original snapshot.
Keep the test panel separate from training and checkpoint selection.

### Choose how much of the encoder to update

With `train cross --train-last-layers 2`, the optimizer updates the last
two transformer blocks and the classifier outside the base model.
Use `--train-last-layers 0` for the classifier alone. Positive counts
require a single PyTorch `ModuleList` at `base_model.layers` or
`base_model.encoder.layer`. A split through shared blocks is rejected.

Omit the option to update all normally trainable parameters except the
input embeddings. Selecting every block still freezes other backbone
parameters such as a pooler. Frozen blocks still run during inference.
The training report records an explicit choice in `train_last_layers`.
The checkpoint keeps the original parameter layout for export and scoring.

### Weight errors by their effect on nDCG

By default, `train cross` runs the listwise and setwise objectives. Pass
`--objectives lambdarank` to train a pairwise model instead. Each pair
with unequal gains contributes a logistic loss weighted by the absolute
change in nDCG@10 if the two candidates traded places. Ranks are computed
within each training window. Tied scores preserve input order. Two items
below rank 10 contribute no pairwise loss to each other.

To focus on the first result, use `--objectives top1`. Only swaps
involving the current leader contribute to the supervised loss. With
binary gains this rewards replacing a negative leader and protecting
a positive one. The optional teacher term still covers the whole window.
Checkpoint selection still uses validation nDCG@10. Check first-result
accuracy separately before deploying `top1-supervised` or `top1-distilled`.

Use `--arm lambdarank-supervised` with `export-cross`, or
`--arm lambdarank-distilled` if you trained with teacher scores.
Compare on held-out queries using the candidate count you expect at
inference time. A short training window cannot model all ranking errors
in a longer list.

### Distill on your own judged windows

Use the same training JSONL for both commands. The teacher scores only training
queries. Each model uses its own tokenizer and effective pair limit.

```sh
python -m barnardia.train.encoders.cross.teacher --model ./teacher-model \
  --train-panel train.jsonl --output ./teacher-scores --max-length 128
barnardia train cross --model ./base --train-panel train.jsonl \
  --validation-panel validation.jsonl --teacher ./teacher-scores \
  --output ./comparison --max-length 128
barnardia train export-cross --training ./comparison --arm listwise-distilled \
  --output ./student
```

By default, export uses the validation winner for the selected arm. Pass
`--seed 42` with `--training` to export a particular run and retain the
effective pair limit. A missing or ambiguous seed fails before export.

With panel teacher scores, the default runs both supervised and distilled
variants of each objective. Use `--modes distilled` to run just those variants.
The saved panel digest covers every byte, including IDs, order and whitespace.
Regenerate scores if the file changes. The run records teacher identity,
effective length and score digest. New `panel-v2` files also store the teacher
fingerprint and pair limit inside the score file. Training rejects a mismatch
with the metadata. Older `panel-v1` scores remain readable but lack the embedded
copy. Regenerate them to check provenance against the saved scores.
Keep the test set out of both commands.

To compare sampling strategies from a checkout, try the synthetic example.

```sh
cat > sample.jsonl <<'EOF'
{"id":"q1","query":"How do I reset my password?","anchor":"a","candidates":[{"id":"a","text":"Use the reset link.","score":1,"gain":1},{"id":"b","text":"Reset your device.","score":2,"gain":0},{"id":"c","text":"Use account recovery to replace your password.","score":3,"gain":1},{"id":"d","text":"Profile settings.","score":4,"gain":null},{"id":"e","text":"See the homepage.","score":0,"gain":0}]}
EOF
python examples/encoder/windows.py sample.jsonl windows --width 3 --seed 0
```

Supply candidates in retrieval order with a numeric first-stage `score` and
one designated positive ID in `anchor`. Use integer gains of 0 or 1 and
`null` for unjudged candidates. Both windows include the anchor and skip
unjudged alternatives. Other positives keep their labels only if selected.
Here `uniform.jsonl` contains a, b and e, while `hard.jsonl` contains a, b
and c. A finite, nonnegative `--prior` adjusts the hard window by retrieval
rank. With a fixed seed and input order the uniform sample stays unchanged.
Generate a separate teacher directory for each file and use one shared
validation panel. Report retrieval misses separately and keep them in the
end-to-end evaluation.

For each exported model, record base and teacher revisions, input limits,
judgment policy, candidate generator, shortlist size, validation criterion,
seed, hardware, latency boundaries and evaluation queries. Compare the same
shortlist budget first. Check recall before increasing the final-stage width
and include both stages in latency measurements.

### Use legacy matched windows and teacher scores

Use a local single-logit Transformers classifier such as
`hotchpotch/japanese-reranker-tiny-v2`. The embedding table stays frozen.
Each optimizer batch contains whole query windows. The four arms cross
listwise and setwise losses with the use of aligned teacher logits.
Select each arm's checkpoint by validation nDCG@10 before scoring test data.

```sh
barnardia train cross --model /path/to/tiny-snapshot \
  --features ./matched --teacher ./teacher --output ./cross-run
python -m barnardia.bench.cross_encoder --training ./cross-run \
  --matched ./matched --unseen ./features \
  --teacher-model /path/to/310m-snapshot --output ./cross-eval
```

The additional test panel uses `./features/test.pt` from the first JQaRA
recipe. The matched recipe excludes those queries. Its candidate widths
can differ from the matched panel, so report the panels separately.
Omit `--teacher-model` to evaluate without a teacher baseline.
Training caps `--max-length` at the tokenizer and model limits and records
the requested and effective lengths in `training.json`. The comparison
starts from the recorded effective length and applies each model's own cap.
See `effective_max_lengths` in `evaluation.json` for the limit used by each arm.
The benchmark times one whole query at a time,
including tokenization, model forward and sorting, after warm-up.
The raw score file preserves the order of each panel's manifest.

A checkpoint contains the trained parameters. Use the exact original model
snapshot and the checkpoint named in `training.json` to export a standalone
model directory for inference with Transformers.

```sh
barnardia train export-cross --model /path/to/tiny-snapshot \
  --checkpoint ./cross-run/listwise-distilled-42/delta.pt --output ./exported
```

## Serve a trained cross-encoder locally

After exporting the model, start the local server.

```sh
python -m barnardia.serve.cross_encoder --model ./exported --port 18087
```

In another shell, download the example request and run the CLI.

```sh
curl --fail --location --output deal-request.json \
  https://raw.githubusercontent.com/tkhshtsh0917/barnardia/v0.1.0/examples/deal-request.json
BARNARDIA_MODEL=local-cross BARNARDIA_BASE_URL=http://127.0.0.1:18087/v1 \
  barnardia rerank --input deal-request.json
```

The loopback adapter returns a complete structured permutation. It scores
query/document pairs independently inside each window. The provider response
omits LLM token usage, so the runtime reports that usage as unknown. For local
performance comparisons, report scored pairs, calls and wall time.

For a global shortlist, send the whole candidate pool in one `top_window`
request and configure the final model on the server. For example, this starts a
two-stage endpoint with a shortlist of 20:

```sh
python -m barnardia.serve.cross_encoder --model ./first-snapshot \
  --final-model ./final-snapshot --shortlist 20 --device mps --port 18087
```

Use `window_size` equal to the candidate count, up to 100, and choose a
`top_k` no greater than the shortlist when only final-model scores should
determine the returned results. The candidate texts go through the same
length-bucketed pair scoring as the benchmark. Each model uses its saved
training input limit or the 256-token default. The server's optional
`--max-length` overrides that choice, subject to model and tokenizer limits.
Candidates outside the shortlist keep their first-stage order, and ties in
final scores follow the original candidate order. If the pool fits the
shortlist, only the final model runs. Use `--device cpu` for a CPU-only launch.

The endpoint executes both stages within one HTTP request. The Rust CLI and
the Python `Reranker` can apply a request deadline, restrict the number of
HTTP attempts and replay the observed permutation. Runtime traces record the
whole provider call. They do not record intermediate scores, or prove that
server inference was cancelled after a deadline. When the provider call fails,
the top-window schedule returns an incomplete result with the original prefix.

The Python toolkit also provides an unordered evidence-pair selector and a
fusion head for frozen full-window and pointwise scores. The
`barnardia.bench.schedule_search` module compares budget-matched local
policy searches from saved pointwise scores. Evaluate winners on query
splits excluded from the search before changing runtime defaults.

## Score a frozen candidate panel

Use `barnardia evaluate` to compare local models with
exactly the same candidates. Supply a JSONL file with one object per query.
Each object has a unique `id`, a `query` string, and an ordered `candidates`
array. Each candidate has an `id`, `text`, and `gain`. Use the JSON integers
`0` and `1`, or `null` for an unjudged candidate. Candidate IDs must be
unique within the query.

Starting with 0.13.0, panel readers reject booleans and floating-point
gains, including `0.0` and `1.0`. If an older panel used these values as
binary labels, convert them to integers and regenerate matching reports.
The `prepare` command also requires a judgment for every candidate.

```sh
barnardia evaluate --kind cross --model ./model-snapshot \
  --output ./cross-scores ./panel.jsonl
barnardia evaluate --kind embedding --model ./ruri-snapshot \
  --output ./ruri-scores ./panel.jsonl --head ./checkpoint.pt
```

The artifact records the SHA-256 of the exact panel bytes, the ordered
candidate IDs, scores, and elapsed time per query. Compare artifacts only
after matching the hashes and IDs. Both modes accept `--device`. The embedding
mode records cosine and any supplied mean-pooling heads. Its timing covers
encoding and all supplied heads together. Head checkpoint names must have
distinct stems. The name `cosine` is reserved for the embedding baseline. Use local paths for files that
contain benchmark text, judgments or weights.

For a cosine-only comparison with a model-specific recipe, pass its JSON with
`--encoder-config`. The default recipe uses no prefixes. A supplied head
restores its saved recipe.

For a two-stage comparison, add `--final-model ./final-snapshot --shortlist 20`
to the cross-encoder command. The first model selects the shortlist and the
final model reranks it. The other candidates retain their first-stage order
below the shortlist. When every candidate fits, the final model scores the
whole query directly. The score artifact records both models and the
shortlist size. In a two-stage query the final scores encode rank order.

To study shortlist size, report positive recall before the second stage
alongside final nDCG. The `barnardia.bench.shortlist` helper
returns the recall and the best nDCG the shortlist could reach with perfect
ordering. Use a metric cutoff no larger than the shortlist. On queries with
no judged positives, both metrics are undefined.

### Candidate-aware evidence baselines

The training package includes a lexical baseline for experiments with evidence
selection. Start with independently scored candidates, keep a shortlist in
descending score order, and build the features from the same excerpts that the
reader receives.

```python
from barnardia.evidence.selection import LexicalEvidence

features = LexicalEvidence.build(query, shortlist_texts)
positions = features.select(shortlist_scores, k=5, strategy="facets")
```

Both strategies combine min-max-scaled relevance with a marginal gain, using
weights of 0.7 and 0.3. `facets` rewards previously uncovered query character
bigrams, with higher weights for bigrams found in fewer shortlist documents.
`facility` rewards improved coverage of shortlist documents using Jaccard
similarity and relevance-weighted target documents. The result contains unique
shortlist positions in greedy selection order. Equal scores use the input order.

Character overlap is a proxy for coverage and redundancy. Evaluate it against
independent scoring with the same candidate pool and reader context. Track the
difference between selecting the right source document and retaining its
evidence in the actual excerpt.

### Extract source spans for a reader

Use `barnardia.evidence.spans.query_spans` after ranking to preserve the
original source text and half-open character offsets in each selected document.
`contiguous` chooses one query-matched span; `complementary` can return two
nonoverlapping spans with complementary matches. Both use query character
bigrams and boundary-aligned windows. Pass the end user's question, the
unmodified source text, and a maximum source character count.

```python
from barnardia.evidence.spans import query_spans

spans = query_spans(query, source, max_chars=120, strategy="contiguous")
excerpts = [source[span.start : span.stop] for span in spans]
```

Measure the reader's rendered prompt before sending it. The source character
limit does not account for tokenization, document IDs, separators, or chat
template overhead. Keep the ranked document IDs fixed when comparing span
extraction, and measure both selected source coverage and the evidence the
reader actually received.

When an existing excerpt is the source of truth, `extend_anchor` can expand
its source interval with adjacent text while retaining the entire anchor.
A reader can try this after accounting for repeated titles and other prompt
overhead. Keep the earlier excerpt when no extension fits its token budget.

## Protect the first result in a set head

For a panel with shared classifier features, an optional anchored checkpoint
runs two small heads on one cross-encoder pass. The anchor selects the first
result, breaking ties in input order. The tail sees only the other candidates.
Both heads must use the same snapshot, token limit and feature layout.
This preserves the first result within the panel, including any error it made.
It cannot recover candidates lost in an earlier window.

```python
from barnardia.rerank.set_head import ANCHORED_FORMAT, AnchoredSetHead
from barnardia.train.objectives import setwise_loss

anchor.eval().requires_grad_(False)
keep = AnchoredSetHead.remaining(anchor(features))
remaining = features.gather(1, keep[..., None].expand(-1, -1, features.size(-1)))
loss = setwise_loss(tail(remaining), gains.gather(1, keep), 4)
```

Here each training row contains more than five candidates, with one gain per
candidate. Optimize only the tail. For export, follow the set head recipe in
[Commands](commands.md#compare-finalists-with-a-set-head) with
`ANCHORED_FORMAT` and `AnchoredSetHead(anchor, tail).state_dict()`.
Use the same `--set-head` flag. The anchored format emits ordinal scores
from the panel size down to one, not logits.

### Distill a winner and a shortlist

For ordinal teacher scores, use the same candidate order for teacher and
student. The following target gives half the probability to the winner and
shares the rest equally among ranks two through five. It ignores the numeric
gaps between ranks. Ties keep the original candidate order.

```python
from barnardia.train.distillation import top_set_distribution
from barnardia.train.objectives import listwise_loss

target = top_set_distribution(teacher_scores, k=5)
distillation_loss = listwise_loss(student_logits, target)
```

Combine this term with supervised loss only on training panels. A single
student can learn the teacher's preferences but does not guarantee the
teacher's first result.

### Fit an evidence policy from reader outputs

When you can enumerate a small set of choices, run the same frozen reader
on each choice. For example, compare a fixed shortlist with a shorter set
selected by intent. Deduplicate identical ordered lists before scoring.
Keep missing-evidence questions in the data. Check each answer against its
source and distinguish correct abstention from a missed answer.

```python
from barnardia.train.utility import reader_utility_loss

loss = reader_utility_loss(policy_logits, observed_rewards, reference=frozen_logits, penalty=0.08)
loss.backward()
```

Each tensor has shape `[queries, choices]`. The objective sums over all
choices, maximizing expected reward with a forward KL penalty from the
current policy to the frozen reference. Group rows by choice count or
evaluate each row separately. Do not pad with fabricated rewards. Only
policy logits receive gradients. Hold out both queries and documents for
evaluation, and check whether gains transfer to another reader.

### Train per-intent support

Use independent supervision when several passages answer the same question.
Split by source question **before** creating missing-evidence or paraphrase
variants. Keep all variants of a question in the same split.

```python
import torch
from barnardia.train.objectives import support_loss

# Two acceptable answers for the first intent. No support for the second.
targets = torch.tensor([[[1.0, 1.0, -1.0], [0.0, 0.0, 0.0]]])
loss = support_loss(logits, targets)
```

Provide one logit per batch item, intent and candidate. Partial support
may use a fractional target. Mark unjudged entries with -1. An all-zero
row teaches absence, while an entirely unjudged row contributes nothing.
Calibrate a threshold on held-out questions before using sigmoid outputs
with `select_evidence`. Include missing and ambiguous cases.

### Estimate the effect of dropping one passage

Run a frozen reader on each full panel and then once per passage with
that passage omitted. Keep the remaining passages in order. Remap citations
before grading. Use the same reward scale and exclude length bonuses if
you want to isolate answer quality.

```python
from barnardia.train.removal import fit_removal_model

model = fit_removal_model(features, full_rewards, omission_rewards, ridge=1.0)
effects = model(new_features.cpu().double()).squeeze(-1)
```

Use inference-time features only, shaped as queries by passages by features.
The returned CPU linear layer predicts the reward after omission minus
the full-panel reward. The intercept is unpenalized. Save its state dict
alongside the feature order and reader configuration. Compare one removal
against dropping the last passage and keeping the entire panel. These
effects may change with citation positions, reader choice and other passages.
They do not estimate the result of removing multiple passages together.

## Train a joint finalist and evidence head

The experimental Python interface uses a frozen, single-logit cross-encoder
with a fast tokenizer and a first-token representation. Provide a panel of
1 to 16 nonblank candidates, explicit intents, binary support for each
intent and candidate, and binary retention labels for each intent and
sentence. The encoder rejects overlong pairs. Split them upstream and keep
a mapping to the original source if needed.

```python
from pathlib import Path

import torch
from barnardia.evidence.extraction import ranked_passages
from barnardia.rerank.evidence import EvidenceRanker, save_evidence_head
from barnardia.train.encoders.cross.evidence_features import EvidenceEncoder
from barnardia.train.encoders.cross.evidence_head import EvidenceHead, evidence_loss

snapshot = Path("local-model")
encoder = EvidenceEncoder(snapshot, max_length=256)
candidates = [{"id": "a", "text": "Open daily. Entry is free."}, {"id": "b", "text": "Closed for repairs."}]
intents = ("What does entry cost?", "Are there repairs?")
panel = ranked_passages(candidates, ["a", "b"])
features = encoder(intents, panel)
support = torch.tensor([[1, 0], [0, 1]])
retention = torch.tensor([[0, 1, 0], [0, 0, 1]])

head = EvidenceHead(features.documents.size(-1))
optimizer = torch.optim.AdamW(head.parameters(), lr=0.001)
optimizer.zero_grad()
loss = evidence_loss(head(features), support, retention, size=1)
loss.backward()
optimizer.step()

path = Path("evidence.pt")
save_evidence_head(path, head, snapshot, max_length=encoder.limit, threshold=0.5)
ranker = EvidenceRanker(snapshot, path)
result = ranker.rerank(intents, candidates, top_k=1)
print(result.ids, result.citations)
```

This illustrates one update. Use many panels and choose the retention
threshold on separate validation data. Sentence columns run through
`passage.spans` in candidate order. Label every cell, including absent
intents. Cache features only for the exact same inputs and snapshot.

The head shares a projection across first-token and mean sentence states.
It combines per-intent document logits by log-sum-exp. The three weights
control listwise relevance, negative log mass of the size-k subsets
covering the most intents, and binary sentence loss. All optimal subsets
share credit. The set loss enumerates combinations during training.
Inference sorts document logits and unions sentence hits, so test coverage
and reader accuracy separately. Two intents require twice the pair count
of a single combined question. The saved head checks the snapshot digest
on reload. The CLI and default ranking policies are unchanged.

### Distill ranking and sentence retention

Use `barnardia.train.encoders.cross.distill.distill_evidence_loss` with
the same output tuple as `evidence_loss`. Supply one teacher logit per
candidate and a matrix of teacher retention probabilities indexed by
intent and sentence. Align both axes to the original panel before training.
Shape checks cannot detect a permutation. Mark unmatched sentences with
`-1` and skip distillation if none align. Teacher targets are detached.

For example, add `0.5 * distill_evidence_loss(output, logits, probabilities)`
to the supervised loss. Temperature applies to the panel distribution only.
Choose the mixture weight on separate validation data and compare against
the same training procedure without the teacher.

### Update the shared encoder

`encoder(intents, panel)` always returns detached features. To update the
encoder, explicitly enable training mode and use `training_features` on
each step. This keeps the graph through the same CPU pooling and alignment
used for inference. Keep the head and labels on CPU. The model may run on
a different device. Cache only features from a frozen encoder.

```python
from barnardia.rerank.evidence import export_evidence_ranker

encoder.model.get_input_embeddings().requires_grad_(False)
encoder.model.train()
head.train()
optimizer = torch.optim.AdamW(
    [{"params": encoder.model.parameters(), "lr": 8e-6}, {"params": head.parameters(), "lr": 5e-4}]
)
optimizer.zero_grad()
features = encoder.training_features(intents, panel)
loss = evidence_loss(head(features), support, retention, size=1)
loss.backward()
optimizer.step()

encoder.model.eval()
head.eval()
output_dir = Path("joint-model")
export_evidence_ranker(output_dir, encoder, head, threshold=0.5)
restored = EvidenceRanker(output_dir / "encoder", output_dir / "head.pt")
```

Use a new output directory. Export saves the updated tokenizer and model
with a head bound to their digest. A head for the original snapshot cannot
be silently reused with the updated weights.

### Learn a reader context policy

Use `barnardia.train.reader_policy.fit_reader_policy` to choose among
alternative contexts such as selected sentences, their neighbors and the
full finalists. For each training query, deduplicate identical reader
inputs and obtain a reward for every remaining action. Retain the mapping
from feature rows to actions. Missing measurements cannot stand in for
negative feedback.

```python
import torch

from barnardia.train.reader_policy import fit_reader_policy

# Action features here are normalized length and estimated support.
panels = [
    (torch.tensor([[0.3, 0.2], [0.7, 0.9]]), torch.tensor([0.0, 1.0])),
    (torch.tensor([[0.2, 0.8], [0.6, 0.5], [0.9, 0.4]]), torch.tensor([1.0, 0.5, 0.0])),
]
policy = fit_reader_policy(panels, penalty=0.05)
new_actions = torch.tensor([[0.4, 0.8], [0.8, 0.4]])
choice = policy(new_actions).argmax().item()
```

The CPU policy maximizes expected measured reward with a KL penalty
toward a uniform reference. Only use features available before generation.
Keep reader outputs, gold evidence and answer keys out of the features.
Save the feature specification and action order with the state dict.
Evaluate against each fixed action on separate queries. This trains the
context selector while leaving the reader and ranking model unchanged.

### Compare pairwise losses

For small, fully judged windows, the experimental Python functions
`barnardia.train.pairwise.pairwise_hinge(scores, gains)` and
`margin_mse(scores, gains, teacher)` accept query-by-candidate matrices.
Each query has equal weight and must contain at least two distinct gains.
Both losses ignore ties and use quadratic space in the window width.
Use aligned raw teacher logits for MarginMSE and audit teacher reversals
before training. These functions do not change the CLI objectives.

### Average repeated training runs

Use `barnardia.train.averaging.average_weights([first, second])` with CPU
dictionaries of floating parameters trained from the same initialization.
Load the returned dictionary into the matching module with strict key checks.
Verify the base revision and tokenizer separately. Keep buffers and optimizer
state out of the average. Evaluate the merged model on held-out queries before
deploying it. The merged model needs only one forward pass.

### Audit potential false negatives

Place one positive first, the current negatives next, and a separate reserve
negative last. Pass the aligned teacher logits to
`barnardia.train.distillation.replace_suspect_negatives`. Use the returned
indices with `gather(1, indices)` on each score and label matrix. The reserve
replaces the highest-scoring current negative. With `only_reversals=True`,
the replacement requires a tie with or a win over the positive. Check the
removed examples for valid hard negatives and compare against random swaps
before adopting the policy.

### Adapt one encoder projection

Use the Python helper below on a dense linear layer. Choose the target
projection for your encoder, freeze the remaining parameters, and create
the optimizer after installing the adapter.

```python
from barnardia.train.encoders.cross.adapter import LowRankProjection

adapter = LowRankProjection(projection, rank=8, alpha=16)
# Install the adapter in the encoder and train its down and up matrices.
projection_for_inference = adapter.merged()
```

The update starts at zero. The adapter owns a frozen copy of the projection.
Replace it with the merged layer before exporting the normal encoder state.
Check score agreement on representative inputs at the deployment precision.

### Spend a second pass on finalists

Use `barnardia.rerank.ensemble.mean_scorer(base, adapted)` as the final
scorer in `barnardia.rerank.scorers.cascade_scorer(first, final, shortlist)`.
Each member receives the same finalists in original input order and returns
one floating logit per text under `score`. The mean is a CPU float64 vector.
Use comparable scales and directions. Each member runs separately, so count
both passes and both resident models when comparing with a single reranker.

### Mine mistakes before assigning negative labels

Run the frozen scorer over training panels only. Given a floating score
matrix and an aligned boolean mask of known positives, use
`barnardia.train.mining.outranking_candidates(scores, positives)`.
The result flags documents strictly above the strongest known positive.
Exclude unreviewable candidates with the optional `eligible` mask.
Queries with no positive produce no flags. Track retrieval misses separately.

Check the flagged passages for other valid answers, missing context and
version differences. Keep ambiguous cases out of hard-negative supervision.
Compare against equally sized random windows on the same queries.

### Check sensitivity to evidence order

Use `barnardia.train.utility_targets.position_weighted_utility` with one
row per ordered context, aligned singleton non-abstention probabilities,
boolean sufficiency labels and a shared vector of position weights.
With uniform weights it matches the fixed-set target on the full row.
A nonuniform prior is an experimental reward. Verify its ranking against
actual grounded answers and abstentions from a held-out reader.

### Training a shortlist

Use `barnardia.train.shortlist.shortlist_loss(scores, positives, k)` with
fully judged windows containing both classes. It compares each required
positive to the highest-scoring negative that must stay below it to reach
maximum recall. When positives exceed the budget, only the best k receive
gradients. The loss does not order the retained documents by graded relevance.

Measure both per-query recall at the deployed cutoff and the final ranking
after the second stage. A query can retain one answer while losing other
valuable evidence. Keep unjudged alternatives out of the negative pool.

### Checking extractive reader outputs

For short literal answers, call
`barnardia.evidence.quotes.resolve_quote(quote, passages, citation, support, threshold=0.5)`.
Use the exact reader order and zero-based indices. Pass `None` for an abstention.
Remove ineligible documents before assembling the prompt. An incorrect reference
can move to a unique supported passage containing the quote. Ambiguous repairs
return `None`. A match only locates text. Evaluate answer accuracy, incorrect
references and lost correct answers separately on held-out content.

### Reading questions separately

For multi-part queries, estimate support for every question and passage.
Use the original column order even when the shortlist changes.

```python
from barnardia.evidence.support import plan_single_reads

support = [[0.2, 0.4, 0.9], [0.1, 0.3, 0.2]]
sources = plan_single_reads(support, [2, 0], threshold=0.5)
assert sources == (2, None)
```

Send each question with its assigned passage and keep that original
index for attribution. Skip questions without a source. Calibrate the
threshold on held-out queries that include missing evidence. Measure
total calls and latency, since two questions can require two reads.
This approach is unsuitable when a single answer needs multiple documents.
Use literal quote checks only when the reader must copy text verbatim.
A paraphrase can be correct without containing an exact span.

## Experimental finalist correction

`barnardia.rerank.interaction.FinalistHead` learns a bounded correction
from preliminary and final logits for the same shortlist. Align the
columns by document ID before training. Use the same models and logit
scales during inference. The pair branch compares each finalist with
every finalist, including itself. Set `interactions=False` to train
a pointwise control.

```python
import torch
from barnardia.rerank.interaction import FinalistHead

head = FinalistHead()
optimizer = torch.optim.AdamW(head.parameters())
optimizer.zero_grad()
scores = head(prior_logits, final_logits)
loss = torch.nn.functional.cross_entropy(scores, target_indices)
loss.backward()
optimizer.step()
```

Use floating matrices of shape `[queries, finalists]` and one correct
column index per query for this example. Train on windows containing
a positive. Include missed positives when evaluating the full pipeline.
This head uses quadratic memory in shortlist width and cannot recover
a candidate lost at the preliminary stage.

### Evaluate citation errors after generation

Use `barnardia.train.utility_targets.citation_adjusted_utility` on judged
responses. It subtracts a user-specified penalty for an incorrect citation
from the position-weighted singleton utility. Estimate position weights
on separate development queries. Report the fixed-set UDCG, grounded
accuracy and abstention rate alongside this experimental score. An
abstention incurs no citation penalty. A different source can also be
correct, so judge its evidence before labeling the citation as wrong.

Use `barnardia.evidence.acceptance.retention_threshold` to calibrate
a filter on non-abstaining proposals. Supply held-out probabilities,
boolean labels for grounded answers and a positive `min_retention`.
Accept scores at or above the returned threshold. It maximizes the
number correct minus the number incorrect while retaining the requested
fraction of correct development answers. Recheck both on unseen queries.

Set `FinalistHead(semantic=True)` and call
`head(prior_logits, final_logits, vectors)` to include pairwise cosine
similarity. Supply finite nonzero floating vectors shaped
`[queries, finalists, hidden_size]` in exactly the same column order.
Reuse pooled query-document states from the final encoder when available.
Keep the pooling method and encoder revision fixed. Store the semantic
flag with the checkpoint and reconstruct the same architecture on load.
The default score-only head retains its original parameter shapes.

### Experiment with candidate context

`barnardia.train.candidate_attention.CandidateAttention` is an experimental
PyTorch module for cached query–document representations. It starts with
zero corrections and learns how other candidates affect each score.
For example, given a floating-point tensor `pairs` of shape
`[batch, width, features]`, matching `scores` and a boolean `valid` mask
of shape `[batch, width]`, compute the adjusted logits with

```python
from barnardia.train.candidate_attention import CandidateAttention

model = CandidateAttention(pairs.shape[-1]).to(pairs)
logits = model(pairs, scores, valid).masked_fill(~valid, float("-inf"))
```

Every query needs a real candidate. Exclude padding from supervision.
Train and save this module separately. Cross-encoder export and serving
cover the independent pair scorer. Attention costs grow quadratically
with the number of candidates per query.

### Calibrate a shortlist boundary

From a checkout or unpacked source distribution, use the original five
candidates in `sample.jsonl` from the window sampling example. The sampled
windows omit the scores and do not preserve retrieval order.
Each candidate needs a finite first-stage logit in `score` and a binary
or null `gain`. Score the training queries out of sample.

```sh
python examples/encoder/calibrate_boundary.py sample.jsonl \
  --protected 1 --depth 5 --retrieval-weight 0.25
```

This searches weights from 0 to 1 in increments of 0.01 by minimizing
listwise cross entropy within ranks 2–5. The sample gives one informative
query and weight 1.0. For ranks 9–16 on your own longer lists, use
`--protected 8 --depth 16`. The script ignores unjudged candidates
after defining that range and skips queries missing either class there.
Check the reported number of informative queries. Use the returned weight
as the third field of `--boundary` in a local cascade. Select the fourth
field (the incumbent bonus) on separate validation queries and compare
against an unchanged shortlist on held-out data.

## Distill binary evidence decisions

Use `barnardia.train.sufficiency.distill_sufficiency(features, probabilities)`
to train a small CPU logistic head on frozen encoder features. Supply a
floating matrix of shape `[examples, features]` and a floating vector of
teacher probabilities in [0, 1]. The targets must give both outcomes
positive total mass. All-zero and all-one vectors are rejected. You can
collect predictions under `torch.inference_mode()`. Exit that context
before fitting the head.

Each row must describe the exact query
and evidence given to the teacher. For sets, pool the encoder features
in the same way during fitting and serving. Retain row IDs, pooling rules
and encoder revision with the fitted state.

Save the returned head's `state_dict()` and restore it with
`AnswerSufficiency(features.shape[1])`. Choose the decision threshold
using independent development labels. Verify false stops and abstentions
on held-out questions before shortening production context.

### Fuse answer sufficiency with relevance

For a frozen single-logit encoder with a linear `classifier`, fit a sufficiency head on the
**inputs to that classifier** in their original feature order. Keep the same local snapshot,
tokenizer and effective pair limit when extracting features, exporting and serving.

```python
from pathlib import Path
from barnardia.train.sufficiency import distill_sufficiency
from barnardia.rerank.sufficiency import export_sufficiency

# One feature row and one teacher probability per query-document pair.
head = distill_sufficiency(features, probabilities)
export_sufficiency(head, Path("encoder"), Path("fusion.pt"), max_length=128, weight=0.25)
```

Load the file with the existing `--set-head fusion.pt` option on the direct model or final
stage (at most 16 candidates). For the CLI the effective limit comes from the snapshot
(`barnardia_max_length`, default 256, capped by the model and tokenizer). Set it before training.
A mismatched digest, limit or classifier width is rejected. Use an external output file.

The encoder runs once. The final window of features and base logits is transferred together
to CPU for a centered float64 projection to preserve small differences.
Exact duplicate texts reuse the first pair of logits before normalization.
On CPU, clip its sigmoid to [1e-10, 1−1e-10] and convert back to logits. Standardize both
columns separately over the current candidates using population standard deviation floored
at 1e-8. The weight in (0, 1) controls the auxiliary share. A singleton scores zero.
These relative scores are not calibrated stopping probabilities. Tune on separate development
questions and check for near ties when switching devices. No teacher or fitted weights ship.

### Score an observed query with a causal decoder

[Transformer query likelihood](https://arxiv.org/abs/2612.25077) measures how likely
the query is to follow a document and a fixed prompt. For a local, text-only causal
decoder with a context of at least 512 tokens, use the training extra and run:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from barnardia.rerank.likelihood import likelihood_scorer

path = "./decoder"
score = likelihood_scorer(
    AutoModelForCausalLM.from_pretrained(path).eval(),
    AutoTokenizer.from_pretrained(path),
    prompt="\nI searched for the following question:\n",
    max_length=512,
)
values = score("When does registration open?", ["Registration opens in May.", "See our map."])
print(values["score"])
```

The scorer encodes the document, prompt and query separately without adding special
tokens. It truncates the end of the document to leave room for the full prompt and
query. An input that cannot fit even one document token raises an error. Only query
tokens contribute to the sum of log probabilities. Larger scores rank higher within
a query. A high score does not establish that the passage answers the question.

Move the model to the selected device before setting `device`. The default batch
size is one because a decoder can return full vocabulary logits at every position.

#### Limit the second pass to close decisions

Use a primary scorer that returns raw floating scores. Choose the maximum top-two
gap on held-out queries. In this example `score` is the decoder scorer above.

```python
from pathlib import Path
from barnardia.rerank.refinement import refine_scorer
from barnardia.rerank.scorers import cross_scorer

primary = cross_scorer(Path("./encoder"), "cpu")
rerank = refine_scorer(primary, score, width=3, max_gap=0.4, weight=0.25)
```

At or below the gap threshold the second scorer sees only the first three texts
in primary rank order. Each scorer's values are standardized on those texts
before blending. Tied results keep their primary order. The remaining order
is unchanged. Both paths return ordinal scores, so apply this step after
any fusion that needs the original logits.

#### Expand a lexical query

Use the same analyzer for the query, feedback documents and search index.
Pass aligned log scores to `rm3_query`. It returns term weights for a second
retrieval pass. It does not contact the index.

```python
from barnardia.rerank.feedback import rm3_query

terms = rm3_query(
    ["registration"],
    [["registration", "opens", "May"], ["campus", "map"]],
    log_weights=[-5.0, -12.0],
)
```

To use the decoder scores above, tokenize those same two documents in the
same order. Convert the score tensor to a list of log weights. This example
uses lowercase words with trailing punctuation removed for the lexical index.

```python
terms = rm3_query(
    ["when", "does", "registration", "open"],
    [["registration", "opens", "in", "may"], ["see", "our", "map"]],
    log_weights=values["score"].tolist(),
)
```

The default keeps up to 200 feedback terms and assigns 60% of the mass to
the original query. Ties at the cutoff favor the first term encountered.
Compare with equal log weights to isolate the effect of the decoder. Rescaling
log weights changes how strongly a document contributes.

#### Distill two teachers without serving a decoder

Align every query and document ID before constructing the tensors. Use complete
panels of equal width, with no padding. The last dimension of `features` contains
the frozen encoder's classifier inputs.

```python
from barnardia.train.panel_teachers import distill_panel_teachers

head = distill_panel_teachers(
    features,  # [queries, candidates, hidden]
    answer_probabilities,  # [queries, candidates]
    query_log_likelihoods,  # [queries, candidates]
    ranking_weight=0.5,
)
```

The ranking teacher contributes the sigmoid of the standardized scores within
each query. A constant panel contributes 0.5. A weight of zero keeps the original
answer targets. A weight of one uses only the ranking teacher. Use the resulting
head with `export_sufficiency` for ranking. Keep it separate from any probability
threshold used to stop retrieval. Compare both teachers alone and together on
the same held-out panels before enabling the blend.

## Collect single-document judgments

From two saved reports on the same text panel, prepare shuffled tasks without method names,
ranks, scores or IDs. The experimental Python helper needs no model or training dependencies.
You can also [import external rankings](commands.md#import-external-rankings).
The [end-to-end example](https://github.com/tkhshtsh0917/barnardia/blob/main/examples/encoder/judgments.py)
combines ordered IDs with full scores and exports a judged training window.

```python
from pathlib import Path
from barnardia.bench.annotation import JudgmentSession

paths = tuple(map(Path, ("panel.jsonl", "before.json", "after.json")))
session = JudgmentSession(*paths, cutoff=3)
tasks = session.next_batch()
```

Give reviewers only the task list and the judgment rubric. Keep even blind tasks private.
Each task shows the panel question and text, which must match what you want to evaluate.
For each task, copy all fields unchanged and add integer `gain` 0 or 1, or null to defer.
Save the cumulative list as UTF-8 JSON in `answers.json`. After each batch,
replace the session with one that reads the updated ledger. Save the confirmed
judgments separately for the comparison CLI.

```python
import json

session = JudgmentSession(*paths, cutoff=3, answers=Path("answers.json"))
Path("judgments.json").write_text(json.dumps(session.judgments()), encoding="utf-8")
tasks = session.next_batch()
```

Use the same cutoff for both steps. The CLI defaults to 10. If your reports
contain multiple score fields, match `baseline_method` and `candidate_method`
to `--baseline-method` and `--candidate-method` on every run.

```sh
barnardia bench --kind compare --baseline before.json --candidate after.json \
  --cutoff 3 --headroom --judgments judgments.json panel.jsonl
```

Deferred tasks stay out of the queue. An empty queue can mean a deferred label
still blocks a decision.
To resolve it, replace the null in the ledger instead of appending a duplicate.
Keys bind tasks to the panel, not a particular ranking or reviewer.

### Turn a training panel into cross-encoder windows

Use a separate panel with `"split": "train"` on **every** row before scoring.
Keep evaluation questions and documents out of this panel. Call
`session.training_batch(3, protect=64, seed=21)` to request missing judgments in the
baseline top three. First it requests any missing leaders, including cases where
all alternatives were negative and headroom review stopped early. Save each batch
and reopen with the cumulative ledger until the batch is empty. Once leaders are
judged or deferred, it completes windows for negative leaders and a seeded sample
of up to 64 positive leaders. Hold the seed and leader labels fixed during
completion. Deferred entries are skipped.

`protect` limits the number of questions sampled from positive leaders. A fully
judged window can use a slot without generating a task. One sampled question can
require several judgments. Track the total review budget separately. Export
includes every eligible window, even if it was complete before sampling.

After the last batch, export from the session that loaded the final ledger:

```python
import json

windows, skipped = session.training_windows(3)
print(skipped)
if windows:
    with open("train.jsonl", "x", encoding="utf-8") as output:
        for window in windows:
            print(json.dumps(window), file=output)
```

Only complete baseline rankings with three judged results and both gains contribute.
The cutoff must cover the width. The candidate report informs review, never the training
order. Do not use these selected windows to estimate population accuracy. See the
[offline example](https://github.com/tkhshtsh0917/barnardia/blob/main/examples/encoder/judgments.py).

With the training extra installed, a single-logit model and a separate fully judged validation
panel, compare the default listwise loss with setwise training for one selected document:

```sh
barnardia train cross --model ./base --train-panel train.jsonl \
  --validation-panel validation.jsonl --set-size 1 --output ./reviewed-run
barnardia train export-cross --training ./reviewed-run --arm setwise-supervised \
  --output ./reviewed-model
```

For multiple positive documents the listwise target divides mass equally. A set size of
one instead rewards their combined probability. Neither objective guarantees an improvement
on unseen questions. Score the exported model on a separate test panel.
