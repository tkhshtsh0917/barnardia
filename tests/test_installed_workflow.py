"""Exercise all public embedding commands with a generated, offline encoder."""

import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from transformers import BertConfig, BertModel, BertTokenizer


def make_snapshot(path: Path, *, extra_tokens: tuple[str, ...] = ()) -> None:
    tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "query", "passage", "a", "b", "c", "d"]
    tokens.extend(extra_tokens)
    tokenizer = BertTokenizer(vocab={token: i for i, token in enumerate(tokens)})
    tokenizer.save_pretrained(path)

    with torch.random.fork_rng():
        torch.manual_seed(8)
        model = BertModel(
            BertConfig(
                vocab_size=len(tokens),
                hidden_size=16,
                intermediate_size=24,
                num_hidden_layers=1,
                num_attention_heads=2,
            )
        )
        model.save_pretrained(path)


def make_panels(root: Path, train_width: int = 4) -> dict[str, Path]:
    panels = {}
    for split, queries in (("train", ("a", "b")), ("validation", ("c",)), ("test", ("d",))):
        words = ("a", "b", "c", "d")
        if split == "train":
            words = words[:train_width]
        rows = []
        for query in queries:
            candidates = [
                {"id": str(i), "text": word, "gain": int(word == query)} for i, word in enumerate(words)
            ]
            rows.append(json.dumps({"id": query, "query": query, "candidates": candidates}))

        panels[split] = root / f"{split}.jsonl"
        panels[split].write_text("\n".join(rows) + "\n", encoding="utf-8")

    return panels


@pytest.mark.parametrize(("train_width", "set_size"), [(3, 2), (4, 3)])
def test_prepare_train_benchmark_and_rank_offline(tmp_path, subtests, train_width, set_size) -> None:
    root = tmp_path

    def cli(module: str, *args: str | Path, stdin: str | None = None) -> str:
        command = {"benchmark": "bench", "rank": "rerank"}.get(module, module)
        options = ("--head", *args) if module == "rank" else args
        result = subprocess.run(
            [sys.executable, "-m", "barnardia", command, *map(str, options)],
            cwd=root,
            env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
            input=stdin,
            capture_output=True,
            check=False,
            text=True,
            timeout=90,
        )
        assert result.returncode == 0, f"{module}:\n{result.stdout}\n{result.stderr}"
        return result.stdout

    snapshot = root / "encoder"
    make_snapshot(snapshot)
    panels = make_panels(root, train_width)

    config = root / "encoder.json"
    config.write_text(
        json.dumps(
            {
                "max_length": 16,
                "pooling": "mean",
                "query_prefix": "query ",
                "document_prefix": "passage ",
            }
        )
    )
    features = root / "features"
    cli(
        "prepare",
        "--encoder",
        snapshot,
        "--config",
        config,
        "--output",
        features,
        "--train",
        panels["train"],
        "--validation",
        panels["validation"],
        "--test",
        panels["test"],
    )
    metadata = json.loads((features / "metadata.json").read_text())
    assert metadata["format_version"] == 1

    heads = root / "heads"
    cli("train", "--features", features, "--output", heads, "--epochs", "1", "--seeds", "42")
    metrics = json.loads((heads / "metrics.json").read_text())
    assert metrics["set_size"] == set_size
    assert {run["name"] for run in metrics["runs"]} == {
        "listwise-attention-42",
        "listwise-independent-42",
        "setwise-attention-42",
        "setwise-independent-42",
    }
    assert all(math.isfinite(run["test"]["ndcg10"]) for run in metrics["runs"])

    relocated = root / "relocated"
    shutil.move(snapshot, relocated)
    check_scores(cli, root, relocated, heads, panels["test"], metadata, subtests)


def check_scores(cli, root: Path, snapshot: Path, heads: Path, panel: Path, metadata: dict, subtests) -> None:
    checkpoints = [heads / f"{objective}-attention-42.pt" for objective in ("listwise", "setwise")]
    output = root / "evaluation"
    cli(
        "benchmark",
        "--kind",
        "embedding",
        "--model",
        snapshot,
        "--output",
        output,
        panel,
        "--head",
        *checkpoints,
    )
    benchmark = json.loads((output / "test.json").read_text())
    assert benchmark["panel_sha256"] == metadata["panel_sha256"]["test"]
    assert benchmark["summary"]["queries"] == 1
    assert "ndcg_at_10" in benchmark["summary"]["methods"]["cosine"]
    assert benchmark["summary"]["latency_ms"]["p95"] > 0
    (row,) = benchmark["rows"]
    request = panel.read_text()

    check_local_examples(cli, checkpoints[0], snapshot)
    check_mixed_panel_bench(cli, root, snapshot, checkpoints, row, benchmark["summary"], request)

    for checkpoint in checkpoints:
        with subtests.test(head=checkpoint.stem):
            state = torch.load(checkpoint, weights_only=True)
            assert state["format_version"] == 1
            assert state["encoder_config"] == metadata["encoder_config"]
            assert state["encoder_sha256"] == metadata["encoder_sha256"]
            assert "encoder" not in state

            ranked = json.loads(cli("rank", checkpoint, "--encoder", snapshot, stdin=request))
            expected = dict(zip(row["ids"], row["scores"][checkpoint.stem], strict=True))
            assert [item["id"] for item in ranked] == sorted(expected, key=expected.get, reverse=True)
            for item in ranked:
                assert item["score"] == pytest.approx(expected[item["id"]], abs=5e-6, rel=0)

            # Version 0 generic heads from 8e8050d load with the same recipe and scores.
            del state["format_version"]
            legacy = root / "legacy.pt"
            torch.save(state, legacy)
            assert json.loads(cli("rank", legacy, "--encoder", snapshot, stdin=request)) == ranked


def check_local_examples(cli, checkpoint: Path, snapshot: Path) -> None:
    examples = Path(__file__).resolve().parents[1] / "examples"
    options = (checkpoint, "--encoder", snapshot, "--input")

    scheduled = json.loads(cli("rank", *options, examples / "local-deal-request.json"))
    assert scheduled["complete"]
    assert len(set(scheduled["ids"])) == 2

    scored = json.loads(cli("rank", *options, examples / "local-score-request.json"))
    assert {row["id"] for row in scored} == {"a", "b", "c", "d"}
    assert all("score" in row for row in scored)
    assert [row["score"] for row in scored] == sorted((row["score"] for row in scored), reverse=True)


def check_mixed_panel_bench(
    cli, root: Path, snapshot: Path, checkpoints: list[Path], original_row, summary, request: str
) -> None:
    panel = json.loads(request)
    mixed_ids = [1, "1", 2, "2"]
    for document, identifier in zip(panel["candidates"], mixed_ids, strict=True):
        document["id"] = identifier

    source = root / "mixed.jsonl"
    source.write_text(json.dumps(panel) + "\n", encoding="utf-8")
    output = root / "mixed"
    cli(
        "benchmark",
        "--kind",
        "embedding",
        "--model",
        snapshot,
        "--output",
        output,
        source,
        "--head",
        *checkpoints,
    )

    report = json.loads((output / "mixed.json").read_text())
    assert report["rows"][0]["ids"] == mixed_ids
    assert report["rows"][0]["scores"] == original_row["scores"]
    assert report["summary"]["methods"] == summary["methods"]
