# Compatibility

[Documentation home](index.md)

| Surface | Compatibility boundary |
| --- | --- |
| Runtime Python | Use `Reranker`, the functions exported by `barnardia`, and documented request fields. Unknown top-level request fields are rejected. Nested candidate objects accept extra fields. Execution records may gain fields, and provider token usage can be missing. |
| CLI | Use the documented `barnardia fake`, `barnardia rerank`, `barnardia replay`, and `barnardia select` commands and JSON request fields. Read structured result fields such as `ids`, `complete`, and `reason`. Avoid parsing error message text. Enable tracing explicitly when needed. |
| HTTP providers | The runtime renders requests for the configured provider profile. Permutation and first-token modes require different provider capabilities. Fix the endpoint, model revision, request profile, and schedule for comparable runs. |
| Replay | Keep the original input, schedule options, and ordered calls. Observation replay uses recorded windows and decisions. Verified replay also checks the rendered request fingerprint. Preserve the original Barnardia version for verification if rendering or fingerprint generation changes. |
| Benchmark reports | Keep the original ordered candidate panel. Barnardia 0.3 accepts the full-score and scheduled top-k reports from 0.2. Reported model fingerprints and resource counts may be absent on older reports. |
| Cross-encoder training | Barnardia 0.4 accepts legacy matched windows and judged JSONL panels. The export command can use a training report to verify the base snapshot and preserve the effective input length. Earlier explicit model-and-checkpoint export remains available. |
| Training | [Training API and artifact compatibility](#training-api-and-artifact-compatibility) covers embedding recipes, feature bundles, and ranking heads. |

The runtime can rerank through any endpoint that implements a supported request
and response contract. Local scheduled inference uses a Python window callback through the same Rust scheduling core. See the
[provider settings](http-runtime.md) and [replay procedure](replay.md).

## Compatibility baseline

Version 0.1.0 starts the public contract for the unified `barnardia`
distribution. Use its documented imports, commands and data formats.
Persist experiment parameters and model artifacts as data. Recreate Python
function references in code when loading a configuration.

## Training API and artifact compatibility

The runtime API is exported by `barnardia`. For training, the public
Python API exports `EncoderConfig` and `TransformerEncoder` from
`barnardia.train`. Model-specific preprocessing is supplied through a
recipe. See the [training guide](training.md) for the `prepare`, `train`,
`evaluate`, and local `rerank` commands and their input and output fields.
Treat additional response fields as additive.

For Ruri preprocessing, generate an encoder configuration with
`examples/encoder/ruri.py`.

Other training modules provide research recipes whose Python implementation
and intermediate files can evolve. Use the original package version and
base snapshot to export a cross-encoder delta, or save an exported
Transformers directory for later inference.

From v1.0 onward, incompatible changes to the documented Python and CLI
interfaces require a package major release. A breaking artifact change
requires a new integer format version, independent of the package version,
and release notes with a migration or regeneration procedure. A release
must read the previous supported format or document how to upgrade it.
New writers use the current format. Keep the package version, dependencies,
and the original model and tokenizer snapshot for strict reproducibility.
The format contract preserves how inputs are interpreted. Numerical scores
can vary with dependency versions, device, or hardware.

| Artifact | Current format |
| --- | --- |
| Embedding feature bundle | `metadata.json` with `format_version: 1`, a complete `encoder_config`, `encoder_sha256`, and the input panel hashes produced by `prepare`. Each of `train.pt`, `validation.pt`, and `test.pt` carries `query` `[B,D]`, `docs` `[B,M,D]`, binary `labels` `[B,M]`, and ordered `qids` and `doc_ids`. Preserve the candidate order. |
| Residual ranking head | PyTorch tensor state and primitive metadata with `format_version: 1`, `encoder_config`, `embedding_size`, `contextual`, `residual_weight`, and `state_dict`. A head inherits `encoder_sha256` when the features carry it. Evaluation and inference check this digest against the supplied local snapshot. |

A recipe records `max_length`, `pooling`, `query_prefix`, and
`document_prefix`. Historical top-level `max_length` and `pooling` fields
must agree with an explicit recipe when present. Readers reject unknown
format versions. Additional top-level metadata can be added within a
version. Keep checkpoints from sources you trust.

Unversioned artifacts load as version 0. Explicit recipes from older
feature bundles and heads are reused. Legacy Ruri artifacts without a
recipe keep the Ruri prefixes, their saved input limit, and their pooling
method. The legacy inference default is first-token pooling when that
field is absent. For benchmarking, unversioned Ruri heads without an
explicit recipe still use the historical mean-pooling, 96-token baseline.
Use `barnardia rerank --head` to run other legacy Ruri heads. Retraining from legacy features
writes a version 1 head with an explicit recipe. To attach a snapshot
digest to a head whose features lacked one, regenerate the features from
the original labeled panels and snapshot, then retrain.

## Experimental strategy selection

The documented local cascade flags control a fixed policy. Both weights
default to zero. Requests never train a policy or choose a coefficient
implicitly. Preserve candidate order and model revisions for reproduction.

Treat strategy routers, finalist interaction heads and reader policy fitting
in submodules as experimental. Pin the source revision and keep the feature
definitions, reader settings and training recipe with any learned weights.
These experiments do not extend the top-level Python API or the replay format.

### Optional review and fusion artifacts in 0.17

Comparison reports keep their previous fields. Blind review works on ranked or scored
reports with a first result and a text panel. Review keys depend on the query ID, question
and displayed text order. Regenerate the manifest when those inputs change.

New exports use `barnardia.sufficiency-fusion.v2` and store the feature center.
The loader still accepts v1 projections with their original folded bias. Re-export
from training to benefit from improved precision on low-variance features.
Both sufficiency formats are separate from residual and
anchored attention files. Older loaders cannot use v2. Earlier attention files still use
their original scoring paths. No fusion is applied by default.

### External reports in 0.22

The [external report writer](commands.md#import-external-rankings) is experimental.
The CLI and `JudgmentSession` can still read earlier ranked and full-score reports.
Use Barnardia 0.22 or later to read imported runs. An untimed external run has
`seconds: null` on all rows and `latency_ms: null` in its comparison summary.
Legacy inputs still require measured seconds. Keep the panel bytes and the
digest recorded during scoring together with each run.

External reports must use the same row format throughout. An incomplete
ranking requires a nonempty failure reason. The reader checks these rules
when loading an external report, including after manual edits. Keep the
writer's schema intact. Extra fields such as a local cascade's `shortlist`
are rejected, since imported rows contain no first-stage record. Older local
and endpoint reports can still omit failure reasons.
