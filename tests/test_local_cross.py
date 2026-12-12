"""Compare direct cross-encoder ranking through the installed entry points."""

import json
import subprocess
import sys
from pathlib import Path
from urllib.request import Request, urlopen

import pytest
import torch
from test_installed_workflow import make_snapshot
from test_serving import network_server
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, RobertaConfig

from barnardia.rerank.scorers import cross_scorer


def test_cross_encoder_rejects_missing_weights_unless_restored(tmp_path):
    make_snapshot(tmp_path)
    config = AutoConfig.from_pretrained(tmp_path, num_labels=1)
    config.save_pretrained(tmp_path)
    model = AutoModelForSequenceClassification.from_config(config)
    checkpoint = tmp_path / "delta.pt"
    embeddings = model.get_input_embeddings().weight
    torch.save(
        {name: param for name, param in model.named_parameters() if param is not embeddings}, checkpoint
    )

    with pytest.raises(ValueError, match="missing inference weights: classifier.bias, classifier.weight"):
        cross_scorer(tmp_path, "cpu")

    scorer = cross_scorer(tmp_path, "cpu", checkpoint=checkpoint)
    assert scorer("query", ["a"])["score"].shape == (1,)

    incomplete = tmp_path / "missing-embeddings"
    incomplete.mkdir()
    AutoTokenizer.from_pretrained(tmp_path).save_pretrained(incomplete)
    state = model.state_dict()
    del state["bert.embeddings.word_embeddings.weight"]
    model.save_pretrained(incomplete, state_dict=state)
    with pytest.raises(ValueError, match="missing inference weights: bert.embeddings.word_embeddings.weight"):
        cross_scorer(incomplete, "cpu", checkpoint=checkpoint)


def test_cross_encoder_requires_room_for_both_inputs(tmp_path):
    make_snapshot(tmp_path)
    config = AutoConfig.from_pretrained(tmp_path, num_labels=1)
    AutoModelForSequenceClassification.from_config(config).save_pretrained(tmp_path)

    with pytest.raises(ValueError, match="at least one token for query and document each"):
        cross_scorer(tmp_path, "cpu", max_length=4)

    scorer = cross_scorer(tmp_path, "cpu", max_length=5)
    assert scorer("query", ["a"])["score"].shape == (1,)


def test_cross_encoder_rejects_multiple_logits_at_startup(tmp_path: Path) -> None:
    make_snapshot(tmp_path)
    config = AutoConfig.from_pretrained(tmp_path, num_labels=2)
    AutoModelForSequenceClassification.from_config(config).save_pretrained(tmp_path)

    with pytest.raises(ValueError, match="one logit per pair, configured num_labels=2"):
        cross_scorer(tmp_path, "cpu")


def test_cross_encoder_reserves_padding_positions(tmp_path):
    make_snapshot(tmp_path)
    config = RobertaConfig(
        vocab_size=11,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=1,
        num_attention_heads=2,
        max_position_embeddings=33,
        pad_token_id=0,
        num_labels=1,
    )
    AutoModelForSequenceClassification.from_config(config).save_pretrained(tmp_path)

    result = cross_scorer(tmp_path, "cpu")("query", ["b " * 50])
    assert result["score"].shape == (1,)


def test_cross_encoder_cli_server_and_benchmark_agree(tmp_path):
    for name in ("first", "final"):
        path = tmp_path / name
        make_snapshot(path)
        config = AutoConfig.from_pretrained(path, num_labels=1, max_position_embeddings=32)
        model = AutoModelForSequenceClassification.from_config(config)
        model.save_pretrained(path)

    options = [
        "--cross-encoder",
        str(tmp_path / "first"),
        "--final-model",
        str(tmp_path / "final"),
        "--shortlist",
        "2",
    ]
    candidates = [
        {"id": identifier, "text": text, "gain": int(identifier == "first")}
        for identifier, text in (("first", "a"), ("second", "a"), ("third", "b " * 50))
    ]
    request = {"query": "query", "candidates": candidates, "top_k": 3}

    def cli(*args, body=""):
        return subprocess.run(
            [sys.executable, "-I", "-m", "barnardia", *args],
            cwd=tmp_path,
            input=body,
            capture_output=True,
            check=True,
            text=True,
            timeout=90,
        )

    direct = json.loads(cli("rerank", *options, body=json.dumps(request)).stdout)
    assert direct["complete"]
    assert sorted(direct["ids"]) == ["first", "second", "third"]
    assert direct["ids"].index("first") < direct["ids"].index("second")

    with network_server("http", options) as port:
        post = Request(
            f"http://127.0.0.1:{port}/v1/rerank",
            data=json.dumps(request).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(post, timeout=15) as response:
            assert json.load(response) == direct

    panel = tmp_path / "panel.jsonl"
    panel.write_text(json.dumps({"id": "q", "query": request["query"], "candidates": candidates}) + "\n")
    cli("bench", "--kind", "local", *options, "--output", "out", str(panel))
    report = json.loads((tmp_path / "out/panel.json").read_text())
    assert report["rows"][0]["result"] == direct
    assert report["shortlist"] == 2
