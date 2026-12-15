# Evidence selection and evaluation

[Documentation home](index.md)

## Try evidence selection

The following example supplies relevance and similarity scores, so it runs
with the default install and needs no model or API key.

```sh
uvx barnardia select <<'JSON'
{
  "method": "mmr",
  "candidates": [["a", 0.9], ["b", 0.8], ["c", 0.7]],
  "similarities": [[1, 0.9, 0.1], [0.9, 1, 0.2], [0.1, 0.2, 1]],
  "k": 2,
  "lambda": 0.5
}
JSON
```

It returns `{"ids":["a","c"]}`. Change `lambda` to `1` to rank by relevance
alone and get `{"ids":["a","b"]}`. Candidate `b` has higher relevance than
`c` but is similar to the already selected candidate `a`.

## MMR evidence-selection baseline

The Rust core and Python binding include a deterministic fixed-size maximal
marginal relevance baseline. For example:

```python
from barnardia import select_mmr

scores = [("a", 0.9), ("b", 0.8), ("c", 0.7)]
similarity = [[1.0, 0.9, 0.1], [0.9, 1.0, 0.2], [0.1, 0.2, 1.0]]
assert select_mmr(scores, similarity, 2, lambda_=0.5) == ["a", "c"]
```

Provide query-specific relevance and a square, exactly symmetric similarity
matrix in candidate order; all values must be finite and between zero and one.
At each step MMR subtracts the largest similarity to a selected document from
weighted relevance. `lambda_` controls the tradeoff and ties retain input
order. A fixed number of documents is returned even if none has positive
utility. This baseline does not calculate embeddings, optimize UDCG, or guarantee
multi-hop coverage. Choose score normalization and `lambda_` on development
data, and evaluate against other selection policies on a held-out pool.

## Submodular facility-location selection

`select_facility_location(candidates, coverage, reference_weights, k, tradeoff)`
is a fixed-cardinality greedy baseline available from Rust and Python. Each
row in `coverage` describes how well each candidate covers one reference item;
reference items need not be candidates. All inputs are finite in `[0, 1]`.
The objective is the `tradeoff`-weighted sum of relevance plus the mean
weighted coverage of references by the best selected candidate. Ties retain
input order. It returns exactly `k` candidates, including for zero marginal gain.

For this normalized monotone submodular objective and a cardinality limit,
greedy has the standard `1 - 1/e` approximation bound in exact arithmetic.
This is a guarantee on the supplied objective, not on retrieval or answer
quality. Coverage estimates, relevance calibration, floating-point error, and
complementary multi-hop evidence are outside that guarantee. Compare the same
fixed pool, k, task annotations and budget against MMR and relevance-only.

## Intent-aware alpha-nDCG

`alpha_ndcg_at_k(ranking, qrels, k, alpha=0.5, exact_ideal=True)` evaluates
binary document-intent labels in a common intent order. The return tuple is
`(alpha_dcg, ideal_alpha_dcg, score, exact_ideal)`. All judged documents,
including those absent from the ranking, are eligible for the ideal. Unjudged
ranked IDs have zero gain; an all-zero ideal yields `None` as the score.

Exact ideal search is bounded to at most 16 judged documents. Setting
`exact_ideal=False` uses greedy ideal normalization with ties broken by qrel
order. This approximation can yield normalized scores above one and is not
clipped. Do not compare values across ideal methods, intent annotations, alpha,
or candidate judgments without recording those choices. Alpha-nDCG measures
intent-aware novelty; it is not a substitute for complete evidence recall,
reader utility, or downstream answer accuracy.
### xQuAD selection

`select_xquad(candidates, coverage, intent_probabilities, k, lambda_)` returns
fixed-size intent-aware selections. Candidates contain IDs and relevance
probabilities, and each coverage row contains candidate relevance probabilities
for one intent. Intent probabilities must sum to one. `lambda_=0` selects by
relevance, while `lambda_=1` selects by expected novel intent coverage. Ties
follow input order. The novelty calculation assumes conditional independence
between selected documents for each intent. The caller supplies and calibrates
all probabilities.

### Selection with required coverage

`select_required_coverage(candidates, coverage, token_costs, max_tokens, k)`
finds the maximum summed relevance among fixed-size sets covering each required
row of the Boolean coverage matrix within the supplied document token budget.
It returns IDs in input order, or `None` when no set is feasible. The exact
search accepts up to 20 candidates and ties use ascending candidate bitmask
order. The caller supplies token counts and must account for shared prompt
and formatting overhead separately. Coverage reflects supplied labels and must
be evaluated against independent annotations.

The required-coverage selector accepts optional `pinned_ids` in Python and
the CLI. Rust callers can use `selection::complete_required_coverage`. The
selector keeps those IDs and fills the remaining slots from the supplied
pool. The complete set must satisfy the coverage rows and token budget.
## nDCG and UDCG

The Rust core also exposes `metrics::ndcg_at_k` (linear gain, ideal from all
provided qrels, unjudged documents counted as zero) and `metrics::udcg_fixed`
(position-independent fixed-size utility using non-abstention probabilities).
The latter requires complete annotations and a nonempty selection; compare
equal-sized selections and evaluate an empty context separately. nDCG returns
`None` when ideal gain is zero. These definitions do not replace task-specific
official evaluators or measure end-to-end RAG answer quality.
The same functions are exported as `barnardia.ndcg_at_k` and
`barnardia.udcg_fixed` in Python.
`select_udcg_fixed` selects the fixed-size maximum for this position-independent
definition given caller-supplied signed utility estimates. It assumes independent,
calibrated utilities; it does not estimate them from ranks or account for
interactions, variable-size selection, or a reader's position effects.
### Offline selection from the CLI

`barnardia select` reads a JSON object from standard input and returns
`{"ids":[...]}`. The methods are `mmr`, `facility_location`, `xquad`,
`required_coverage`, and `udcg_fixed`. They accept the corresponding
Python selector inputs described above, with `lambda` as the JSON field for
Python's `lambda_` and optional `gamma` for UDCG (default 1/3). The CLI
returns `{"ids":null}` for an infeasible required-coverage selection.
Invalid inputs exit with an error. Selectors accept scores and annotations
from the caller and run locally without calling the ranking endpoint.

```json
{
  "method": "xquad",
  "candidates": [["a", 0.9], ["b", 0.8], ["c", 0.7]],
  "coverage": [[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
  "intent_probabilities": [0.5, 0.5],
  "k": 2,
  "lambda": 0.5
}
```

## Extract sentences after reranking

Pass the original candidates and the ordered IDs returned by a completed
rerank request. Use the same source texts even if a ranking window was
truncated. The scorer receives the intents and ranked passages, and returns
one probability row per intent over all sentences in passage order.

```python
from barnardia.evidence.extraction import extract_evidence

candidates = [{"id": "a", "text": "Open daily. Entry is free."}]
result = {"ids": ["a"]}
citations = extract_evidence(
    candidates,
    result["ids"],
    ["When?", "How much?"],
    lambda intents, passages: [[0.9, 0.1], [0.2, 0.8]],
    threshold=0.5,
)
assert citations[1].text == "Entry is free."
assert citations[1].intents == (1,)
```

Each citation has a document ID and half-open Python character offsets
in that document. A repeated sentence at another position has its own
citation. The built-in splitter uses line breaks and sentence punctuation.
Inspect it on abbreviations and tables before use. Set `neighbors=1` to
include adjacent sentences or pass a `protect` predicate for exceptions.
Context retained solely by these options has no attributed intent. Missing
hits can yield an empty tuple. Count labels, separators and the chat template
against the reader's token limit before sending the context.

### Keep linked lines together

Use the citations from `extract_evidence` or `EvidenceRanker.rerank` as
anchors. Pass them in priority order. The packer follows links within each
document, admits each group in full if it fits, and returns original lines
in source mapping order and then offset order. Shared lines cost space once.

```python
from barnardia.evidence.audit import audit_citations
from barnardia.evidence.extraction import extract_evidence
from barnardia.evidence.structure import japanese_links, pack_evidence

sources = {"terms": "区分 | 上限\n一般 | 100円\n学生 | 50円"}
anchors = extract_evidence(
    [{"id": "terms", "text": sources["terms"]}],
    ["terms"],
    ["学生の上限は？"],
    lambda *_: [[0.1, 0.1, 0.9]],
    threshold=0.5,
)
packed = pack_evidence(sources, anchors, max_chars=20, links=japanese_links)
excerpt = "\n".join(c.text for c in packed)
assert excerpt == "区分 | 上限\n学生 | 50円"

proofs = [{"terms": ["区分 | 上限", "学生 | 50円"]}, {"faq": ["学生の上限は50円"]}]
audit = audit_citations(proofs, {"terms": excerpt}, ["terms"])
assert audit.exact_citations
```

The Japanese heuristic links adjacent rules, exceptions, effective dates,
FAQ pairs and the first line of a contiguous pipe table. Supply your own
`links(lines, index)` returning zero-based line indices for other formats.
It sees stripped lines including blank separators. An entire oversized group
can be skipped. Budget characters include a newline between retained lines
within one document. Check the final serialized token count separately.

For offline evaluation, annotate each sufficient combination separately.
The audit requires all literal quotes in at least one combination and
reports context coverage, reference validity, sufficient citations and
exact citations separately. Extra citations can preserve sufficiency but
lose exactness. Check source provenance, claim accuracy and abstention
independently. Fixed UDCG measures the selected documents before pruning
when its probabilities were collected on full documents. Recompute labels
and probabilities on the excerpts to measure a changed fixed-size context.

### Learn from several readers

For each training question, deduplicate identical prompts and measure every
remaining action with every reader. Keep columns in the same order as the
action features and use a common reward scale.

```python
import torch

from barnardia.train.reader_policy import fit_reader_policy, reader_regret_rewards

features = torch.eye(3)
rewards = torch.tensor([[1.0, 0.7, 0.0], [0.0, 0.7, 1.0]])
target = reader_regret_rewards(rewards, worst_weight=0.5)
policy = fit_reader_policy([(features, target)], penalty=0.05)
assert policy(features).argmax().item() == 1
```

Each reader's best action has zero shortfall. The weight interpolates
between mean and maximum shortfall per action. This balances readers with
different baseline accuracy. The result still depends on the selected
readers and observed actions. Use separate evaluation questions and report
quality and input cost per reader.

### Measure marginal utility with complete panels

Measure a frozen reader on every subset of a small panel, including the
empty context. Use a stable document order within each subset. In mask
order, the two-document panel is empty, A, B, then A and B together.

```python
import torch

from barnardia.train.coalitions import exact_shapley

# Only the combination answers the question.
values = exact_shapley(torch.tensor([0.0, 0.0, 0.0, 1.0]))
torch.testing.assert_close(values, torch.tensor([0.5, 0.5]))
```

These contributions attribute the full reward relative to the empty
baseline. Redundant and complementary documents can have identical
individual contributions. Keep the subset rewards for learning interactions.
The cost doubles with each new document. Never fill missing outcomes with
zero or use evaluation answers to select documents at inference time.

### Learn joint utility

`EvidenceSetValue` shares a document encoder across the panel. Its first
output scores the requested subsets relative to an empty context. Its second
output predicts a marginal contribution for each document. The learned
interaction uses the sum of the selected representations, so jointly
reordering document features and membership columns preserves set scores.

```python
import torch
from torch.nn.functional import mse_loss

from barnardia.train.coalitions import exact_shapley
from barnardia.train.set_utility import EvidenceSetValue

features = torch.tensor([[[0.9, 0.2], [0.4, 0.6]]])
membership = torch.tensor([[False, False], [True, False], [False, True], [True, True]])
rewards = torch.tensor([[0.1, 0.2, 0.3, 1.0]])

model = EvidenceSetValue(width=2)
scores, gains = model(features, membership)
loss = mse_loss(scores, rewards - rewards[:, :1]) + mse_loss(gains, exact_shapley(rewards))
loss.backward()
```

At inference, generate masks only for eligible subsets. For example,
six finalists have fifteen pairs. Choose the highest scoring pair, then
apply a consistent presentation order. Train with that order too. The
features must be available without reader answers or reference labels.
A learned score does not certify that the context supports an answer.

### Add a fixed-size utility target

`fixed_set_udcg` computes the same position-independent metric as
`barnardia.udcg_fixed` for a batch of fully labeled panels. Every mask
selects the same positive number of documents. Measure each reader on
the actual singleton passages and label whether each passage contains
the answer. A high probability of answering on a distractor lowers utility.

```python
import torch

from barnardia.train.utility_targets import fixed_set_udcg

probability = torch.tensor([[0.9, 0.8, 0.1]])
sufficient = torch.tensor([[True, False, False]])
pairs = torch.tensor([[True, True, False], [True, False, True]])
targets = fixed_set_udcg(probability, sufficient, pairs)
assert targets[0, 1] > targets[0, 0]
```

Combine the detached targets with measured answer rewards for the same
actions before calling `reader_utility_loss`. For questions where only
a combination suffices, omit the singleton-based term. Keep unanswerable
questions separate and measure correct abstention. Do not reuse singleton
probabilities after changing the reader, prompt or passage text.

### Select the final two documents

Use `select_evidence_pair` for a panel of 2–16 finalists. It evaluates
all pairs at once and returns their zero-based positions in input order.
It does not rewrite the baseline ranking or assign a relevance probability
to each document. Supply the trained head and the same feature schema,
normalization, model revision and document preparation used in training.

```python
from barnardia.rerank.utility import select_evidence_pair


def final_context(trained_head, features, candidates):
    if len(candidates) != features.size(0):
        raise ValueError("one feature row is required per candidate")
    left, right = select_evidence_pair(trained_head, features)
    return [candidates[left], candidates[right]]
```

Exact ties prefer earlier inputs. Validate pair selection, answer accuracy
and abstention for each reader before enabling the policy in a deployment.

If the model learned a correction to the baseline, pass
`prior_scores=logits` to `select_evidence_pair`. Each pair receives the
sum of its two baseline logits plus the learned joint score. Use the same
logit scale and candidate construction as in training. A head trained on
one positive pair and one distractor may behave poorly on a large panel
where many pairs contain no relevant document. Include such pairs in
training when they can occur in deployment.

### Train on a sample of pairs

A panel of 16 documents contains 120 pairs. If you evaluate only a subset
with the reader, use `barnardia.train.utility.observed_utility_loss`.
Give each query a boolean mask over pairs in the same order as the logits,
rewards and reference logits. Mark at least two measured pairs per query.
You can leave the other rewards as NaN. Include pairs missing one or both
required sources, and score incorrect citations and abstentions separately.

The loss compares only measured alternatives and gives each query equal
weight. It provides no gradient for the other pairs. Keep a supervised
objective over the full panel to learn how to rank those alternatives.

### Update a sequential selector from prefix rewards

For a policy that selects documents without replacement, measure the
reader after each selection. Keep a frozen reference and evaluate its own
greedy prefixes once per query. The two utilities in
`barnardia.train.prefix_policy` support this step of
[RRPO](https://aclanthology.org/2026.acl-long.1406/).

1. Save the sampled positions and the exact logits used to sample them.
   Keep document columns in the original panel order.
2. Call `prefix_advantages(rewards, baseline)` with one reward per sampled
   prefix and the greedy reference rewards at matching lengths. The
   terminal value is zero. Normalize the returned advantages over the
   training batch if needed.
3. Recompute current and frozen reference logits on the **sampled**
   histories. Only the baseline uses the reference's own greedy histories.
   Use `clipped_rerank_loss(logits, actions, advantages, rollout=old,
   reference=frozen)` for each update. Previously selected positions are
   excluded automatically. Use finite scores before masking.
4. Sample again after the update cycle. Compare with the unchanged
   sequential policy using the same decoding order and reader.

These functions do not generate trajectories, grade answers or implement
a particular reader reward. Sampling and evaluation must agree on which
documents can be chosen. A policy with extra filters such as a changing
shortlist needs a matching support mask and is outside this interface.

### Present two passages in question order

When the query has two explicit parts, match the selected passages to
those parts before building the reader prompt. This uses a separate
support matrix and leaves the relevance ranking unchanged.

```python
import torch

from barnardia.rerank.utility import order_evidence_pair

# Rows are questions. Columns are the two selected passages.
support = torch.tensor([[0.1, 0.8], [0.9, 0.2]])
order = order_evidence_pair(support)
assert order == (1, 0)
```

The order maximizes the sum of assigned scores. Exact ties preserve the
input order. Use comparable affinities, such as the fraction of each
question's character bigrams found in the passage. Keep a mapping from
prompt positions to source IDs for citation checks. Assignment does not
test whether the evidence is sufficient. Evaluate missing evidence and
reversed questions separately before enabling this option.

### Abstain on individual questions

A missing source for one question should not discard another question's
answer. For questions that each need at most one passage, supply support
estimates in the original candidate order. Calibrate the threshold on
held-out cases that include missing evidence.

```python
from barnardia.evidence.support import match_intents

sources = match_intents(
    [[0.81, 0.12], [0.34, 0.93]],
    threshold=0.7,
    eligible=[True, False],
)
assert sources == (0, None)
```

Here the second passage has expired. Retain the first answer and report
insufficient evidence for the second. The same passage can support more
than one question. Use known validity metadata for eligibility. A match
does not guarantee that the generated text follows the passage.

### Learn the question-to-passage mapping

With the training extra installed, fit a shared scorer on paired features.
Include panels where none of the passages support a question. Use binary
targets so one passage can support multiple questions. Do not label
unjudged alternatives as negative.

```python
import torch
from torch.nn import functional as F

from barnardia.train.intent_support import IntentSupport

# One panel, two questions, two passages, one feature.
features = torch.tensor([[[[0.9], [0.3]], [[0.2], [0.1]]]])
targets = torch.tensor([[[1.0, 0.0], [0.0, 0.0]]])
model = IntentSupport(width=1)
loss = F.binary_cross_entropy_with_logits(model(features), targets)
loss.backward()
```

After training, apply sigmoid to the logits, then use the resulting rows
with `match_intents`. Each score uses the other passages for that question.
Remove invalid sources before scoring and map positions back to source IDs.
Tune the threshold on separate panels of the same size and difficulty.

### Compare answering with abstaining

Use `barnardia.train.answer_rewards.answer_action_rewards` on **labeled
training proposals** to build a reward matrix. Column zero means abstain,
column one means return the proposed answer. Score each question separately.
A valid citation alone is insufficient. Check that the passage supports
the answer, that important conditions are present and that facts such as
negation and numbers are preserved. Use version metadata when available.

Use the matrix as the target for `reader_utility_loss` with policy logits
in the same action order. The policy inputs must be available at serving
time. Keep reference labels out of inference. Measure false answers on
missing evidence and lost correct answers on complete panels separately.

### Retry only disputed answers

Use original zero-based passage positions, even if the reader saw a different
presentation order. With a budget of one, the second question below gets a
fresh read of passage 1. The first answer remains available.

```python
from barnardia.evidence.reread import plan_rereads

plan = plan_rereads(
    [[0.9, 0.1], [0.2, 0.8]],
    citations=[0, 0],
    threshold=0.7,
    retry_floor=0.3,
    budget=1,
)
assert plan.accepted == (0, None)
assert plan.pending == ((1, 1),)
```

Calibrate both cutoffs on held-out data. Each pending pair consumes one
additional reader call if executed. Apply the remaining time and token
budget before dispatch. Keep the abstention if the reader cannot answer
from the single passage. Never attach its ID to the previous answer.

### Train presentation and acceptance together

Use `barnardia.train.joint_utility.joint_reader_loss` when every proposed
presentation has a recorded reader response. A presentation is an ordered
set of passages. Compute one logit per presentation from information
available **before** generation. Use the generated response only to
score the two decisions for each question, abstain and answer.

For example, compare two sets in both orders. This gives four presentation
logits per query. With two questions, the decision logits have shape
`[batch, 4, 2, 2]`. Use `answer_action_rewards` to label the decisions.
For a missing answer, give both decisions the abstention reward and fix
both decision distributions to the same constant. Never impute an
unobserved presentation as an abstention.

The objective adds the evidence reward to the mean expected answer
reward. Set the evidence reward to zero for an answer-only control.
For independently answerable questions, one option is to average
`fixed_set_udcg` over questions and reuse the set value for both orders.
Estimate each singleton with the same reader. Only the answer outcomes
can distinguish the two orders in this setup. Use held-out queries to
check both correct answers and unnecessary abstentions.

### Limit how far a pair may fall below the baseline

A learned correction can overwhelm strong individual scores under a
domain shift. Pass `max_prior_drop` alongside `prior_scores` to
`select_evidence_pair` to restrict which pairs may win. If the best
prior sum is 9 and the limit is 2, every pair scoring at least 7 on
the prior remains eligible. The combined score chooses among them.

The default is unrestricted. Zero preserves the best prior sum and lets
the correction break ties. Choose the limit on held-out data in the
scorer's own units. Recheck it after changing score scales.

### Retain the uncorrected pair

Use `barnardia.rerank.utility.evidence_pair_options` with a residual
head to compare several correction strengths in one forward pass.
Position zero holds the two highest individual priors, including when
the full correction would remove both. Positions 1 through 4 use
25%, 50%, 75% and 100% of the correction by default. Each pair uses
zero-based positions in input order.

Keep the first occurrence of each pair before evaluating alternatives,
for example with `tuple(dict.fromkeys(options))`. The baseline is
available for comparison but can still lose the final selection.

### Learn when to change the pair

Use `barnardia.train.pair_router.PairRouter` to compare the distinct
options. Keep the original pair first. For each option, supply the same
features at training and prediction time, such as the drop in prior
score, the support for each question, and overlap between passages.

```python
import torch
from barnardia.train.evidence_pairs import accepted_pair_loss
from barnardia.train.pair_router import PairRouter, choose_pair_option

features = torch.tensor([[[0.0, 0.3], [1.2, 0.9]]])
accepted = torch.tensor([[False, True]])
router = PairRouter(width=2)
loss = accepted_pair_loss(router(features), accepted)
loss.backward()
```

Label every equally good pair as accepted. Queries where all choices
tie have zero selection loss. If you pad the batch, set padded logits
to negative infinity and padded labels to false before computing loss.
Use finite padding for the feature inputs. After training, call
`choose_pair_option` with one unpadded logit vector. It keeps option
zero unless another option beats it by more than the specified margin.
Calibrate the margin on separate queries before testing.

### Check what a retry preserved

Once both answers cite the same eligible passage, apply
`barnardia.evidence.consistency.consistent_reread` as an additional
filter. Pass an extractor returning `AnswerFacts` with normalized
values and qualifiers. Include units and field names so that an
amount, a deadline and a count cannot match by accident. Mark negation
and exceptions with enough detail to distinguish their scope.

The second answer must preserve the first answer's values, use only
values in the source and retain the source's qualifiers. Set
`require_quote=True` to require a literal substring as well.
If the extractor detects no facts, the value and qualifier checks can
pass even for an irrelevant answer. Check relevance and abstention
separately. A true result alone does not justify a citation.

### Choose a support threshold

Use `barnardia.evidence.calibration.support_threshold(scores, sufficient)` on a
held-out development sample with both answerable and unanswerable questions.
Supply probabilities and boolean judgments for eligible sources only. Each
row can have its own width. The rule balances selecting a sufficient passage
on answerable questions and abstaining on unanswerable ones. Pass the result
to `match_intents` unchanged. Never treat an unjudged source as a negative.

## Read a shortlist one question at a time

For questions that each have a single supporting passage, a reader can
extract a short answer from one document at a time. The following example
uses the Python library without a model. In an application, supply calibrated
support estimates for each question and discard expired sources before
building the shortlist.

```python
from barnardia.evidence.support import plan_single_reads

documents = ["Old price list", "Returns within 14 days", "Ships on Mondays"]
support = [[0.9, 0.1, 0.8], [0.9, 0.3, 0.2]]
sources = plan_single_reads(support, [2, 1], threshold=0.5)
assert sources == (2, None)
assert documents[sources[0]] == "Ships on Mondays"
```

Send only the first question to the reader and keep its original source
index. Report missing evidence for the second. Calibrate the threshold on
examples with and without adequate evidence. Compare correct answers lost
to abstention, incorrect references, total calls and latency.

For a reader that returns verbatim spans and passage indices,
`barnardia.evidence.quotes.resolve_quote` can identify a unique source
within the passages shown to the reader. A literal match can also occur
inside a larger number or in a sentence with different conditions.
Validate units, number boundaries, exceptions and negation separately.
Avoid this filter for paraphrases. Questions that need several sources
should keep the full evidence set.

See [training and evaluation](training.md) for the optional learning tools.

## Decide when an extract is sufficient

A relevant passage can still yield an incomplete answer. Train on proposals
from a frozen extractor. Label an extract true only when it answers the
question completely and the source supports it. Keep article groups separate
across fitting, calibration, and testing.

```python
import torch
from barnardia.train.sufficiency import fit_sufficiency
from barnardia.evidence.acceptance import acceptance_threshold

# Toy columns represent boundary confidence and passage support.
features = torch.tensor([[0.1, 0.2], [0.2, 0.9], [0.8, 0.9], [0.9, 0.9]])
model = fit_sufficiency(features, torch.tensor([False, False, True, True]))
dev = torch.tensor([[0.3, 0.5], [0.75, 0.95], [0.9, 0.95]])
threshold = acceptance_threshold(model(dev).tolist(), [False, True, True], max_error=0.1, min_accepted=2)
proposal = torch.tensor([[0.85, 0.9]])
use_extract = threshold is not None and model(proposal).item() >= threshold
```

Never accept an empty proposal. If the gate declines, call the reader or
abstain. The development error cap is empirical. Report accepted counts,
errors, and reader calls on separate test data. Save the fitted state dict,
feature order, extractor version, and threshold together. Restore with
`AnswerSufficiency(width).load_state_dict(...)` on the new model instance.
