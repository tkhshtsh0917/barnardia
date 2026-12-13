# Train a Qwen3.5 first-token reranker

This experimental recipe uses a local MLX-LM Qwen3.5 text checkpoint on
Apple Silicon. It reads all candidates in a window and sorts the logits for
their single-token IDs at the first generation position. Each fit uses a
LoRA adapter on the query and value projections of the final full-attention
block. The listwise loss supervises the distribution across all candidates.
The setwise loss maximizes the total probability of all highest-gain
subsets of the specified size. Scoring runs a single forward pass.

From the source checkout, use a Python 3.12 environment with Barnardia and
MLX-LM installed. The recipe was exercised with MLX 0.31.2, MLX-LM 0.31.3,
and Transformers 5.24.0.

```sh
python -m pip install 'barnardia[training]' 'mlx-lm==0.31.3' \
  'mlx==0.31.2' 'transformers==5.24.0'
```

Supply a local `mlx-community/Qwen3.5-0.8B-4bit` snapshot and disjoint
train, validation, and test panels in Barnardia's
[judged JSONL format](https://tkhshtsh0917.github.io/barnardia/training/#score-a-frozen-candidate-panel).
Each query needs three to ten candidates with binary labels. Each training
window needs a positive and a negative, and `--set-size` must be smaller than
the training width. Use `--set-size 2` on three-candidate training windows.
Prompt limits include the chat template and candidate
labels. Choose excerpts before running the recipe. Prompts over the budget
are rejected so candidates keep the same text across runs.

```sh
python examples/decoder/train_qwen35.py --model ./qwen35-08b train \
  --train-panel train.jsonl --validation-panel validation.jsonl \
  --objectives listwise setwise --set-size 3 --output ./decoder

python examples/decoder/train_qwen35.py --model ./qwen35-08b score \
  --panel test.jsonl --warmup-panel train.jsonl --format benchmark \
  --output ./base.json

python examples/decoder/train_qwen35.py --model ./qwen35-08b score \
  --panel test.jsonl --warmup-panel train.jsonl --adapter ./decoder/listwise \
  --format benchmark --output ./listwise.json

barnardia bench --kind compare --baseline ./base.json \
  --candidate ./listwise.json test.jsonl --output comparison.json
```

The output directories contain adapter weights, fingerprints for the base
snapshot and input panels, and per-epoch validation metrics. The best
validation nDCG@10 selects each saved adapter. Training and validation
questions must have disjoint IDs and normalized text. An optional integer
`pool_positives` records the count of positives in the pool before a shortlist
was built. Scoring accepts panels with zero positives. During validation, the
recipe skips questions with zero positives in the pool and requires at least
one question with a known positive. The generic
`bench --kind compare` command computes metrics on the candidates provided
in the benchmark panel.

The default scoring output is JSONL with the score for each candidate,
the ranked positions, prompt token count, and measured time. Benchmark
format adds the panel fingerprint and candidate IDs for offline comparisons.
Completed scores are published together. A failed run leaves the output path
available for retry.
Token counts describe the scored prompt in this model's tokenizer. The
recipe caches frozen activations during training, so memory grows with the
number and length of the training prompts.
