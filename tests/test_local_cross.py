"""Compare direct cross-encoder ranking through the installed entry points."""

import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen

import pytest
import torch
from test_installed_workflow import make_snapshot
from test_serving import network_server
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, RobertaConfig

from barnardia.rerank.scorers import cross_scorer
from barnardia.rerank.set_head import FORMAT, SetHead
from barnardia.train.encoders.embedding.snapshot import snapshot_digest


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


def make_head(snapshot: Path) -> dict:
    head = SetHead(16)
    with torch.no_grad():
        head.head.weight[0, 0] = 1
    return dict(
        format=FORMAT, max_length=32, model_sha256=snapshot_digest(snapshot), state_dict=head.state_dict()
    )


def test_set_head_alignment_and_validation(tmp_path):
    make_snapshot(tmp_path)
    config = AutoConfig.from_pretrained(tmp_path, num_labels=1, max_position_embeddings=32)
    model = AutoModelForSequenceClassification.from_config(config).eval()
    model.save_pretrained(tmp_path)

    data = make_head(tmp_path)
    path = tmp_path / "set.pt"
    torch.save(data, path)
    run = cross_scorer(tmp_path, "cpu", set_head=path)
    docs = ["a b c", "a", "b c"]
    actual = run("query", docs)["score"]
    torch.testing.assert_close(run("query", docs[::-1])["score"], actual.flip(0))

    tokenizer = AutoTokenizer.from_pretrained(tmp_path)
    inputs = tokenizer(["query"] * 3, docs, padding=True, return_tensors="pt")
    head = SetHead(16).eval()
    head.load_state_dict(data["state_dict"])
    with torch.inference_mode():
        hidden = model.bert(**inputs).pooler_output
        features = torch.cat([hidden, model(**inputs).logits], dim=1)
        torch.testing.assert_close(actual, head(features[None])[0])

    with pytest.raises(ValueError, match="16 candidates"):
        run("query", ["a"] * 17)
    for field, value, message in [
        ("model_sha256", "", "snapshot"),
        ("max_length", 31, "token limit"),
        ("format", "v2", "format"),
        ("state_dict", {}, "weights"),
    ]:
        torch.save({**data, field: value}, path)
        with pytest.raises(ValueError, match=message):
            cross_scorer(tmp_path, "cpu", set_head=path)

    data["state_dict"]["head.bias"].fill_(float("nan"))
    torch.save(data, path)
    with pytest.raises(ValueError, match="nonfinite"):
        cross_scorer(tmp_path, "cpu", set_head=path)


@pytest.mark.parametrize("use_head", [False, True])
def test_cross_encoder_cli_server_and_benchmark_agree(tmp_path, use_head):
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
    if use_head:
        path = tmp_path / "set.pt"
        torch.save(make_head(tmp_path / "final"), path)
        options.extend(["--set-head", str(path), "--first-weight", "0.25", "--retrieval-weight", "0.125"])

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
    if use_head:
        assert report["first_weight"] == 0.25
        assert report["retrieval_weight"] == 0.125
        assert report["set_head_sha256"] == sha256(path.read_bytes()).hexdigest()
        cli("bench", "--kind", "cross", "--model", *options[1:], "--output", "scores", str(panel))
        scored = json.loads((tmp_path / "scores/panel.json").read_text())
        assert scored["retrieval_weight"] == 0.125
        assert scored["set_head_sha256"] == report["set_head_sha256"]
        scores = scored["rows"][0]["scores"]["score"]
        order = sorted(range(3), key=scores.__getitem__, reverse=True)
        assert [candidates[i]["id"] for i in order] == direct["ids"]


def test_set_head_rejects_oversized_cascade_before_loading(tmp_path):
    from barnardia.rerank.scorers import cross_pipeline

    with pytest.raises(ValueError, match="16 finalists"):
        cross_pipeline(tmp_path, "cpu", final_model=tmp_path, shortlist=17, set_head=tmp_path / "set.pt")


def test_cross_window_schedule_counts_repeated_candidates(tmp_path, monkeypatch):
    from barnardia.bench import scheduled
    from barnardia.rerank import local_cross

    def scorer(*args, **kwargs):
        return lambda query, texts: {"score": torch.arange(len(texts), dtype=torch.float32)}

    monkeypatch.setattr(local_cross, "cross_pipeline", scorer)
    make_snapshot(tmp_path)
    docs = [{"id": key, "text": key, "gain": int(key == "d")} for key in "abcd"]
    panel = tmp_path / "data.jsonl"
    out = tmp_path / "out"
    # Two four-document windows overlap by two documents.
    docs.extend({"id": key, "text": key, "gain": 0} for key in "ef")
    panel.write_text(json.dumps({"id": "q", "query": "q", "candidates": docs}) + "\n")

    scheduled.main(
        [
            "--kind",
            "local",
            "--cross-encoder",
            str(tmp_path),
            "--schedule",
            "sliding",
            "--window-size",
            "4",
            "--output",
            str(out),
            str(panel),
        ]
    )
    report = json.loads((out / "data.json").read_text())
    assert report["rows"][0]["scored_pairs"] == 8
    assert report["schedule"]["stride"] == 2


def test_window_defaults_and_limits_match_direct_ranking():
    from barnardia.rerank.local_cross import WindowedCrossEncoder

    def rank(request):
        return {"ids": [d["id"] for d in request["candidates"]]}

    run = WindowedCrossEncoder(rank, {"schedule": "sliding", "window_size": 2, "stride": 1})
    request = {"query": "q", "candidates": [{"id": key, "text": key} for key in "abc"]}
    assert run(request)["ids"] == list("abc")
    assert run.record(request)["result"] == run(request)
    for k in [True, 0, -1, 4]:
        with pytest.raises(ValueError, match="top_k"):
            run({**request, "top_k": k})


def test_duplicate_logits_stay_tied_before_finalist_standardization(tmp_path, monkeypatch):
    from barnardia.rerank import scorers

    make_snapshot(tmp_path)
    config = AutoConfig.from_pretrained(tmp_path, num_labels=1, max_position_embeddings=32)
    AutoModelForSequenceClassification.from_config(config).save_pretrained(tmp_path)
    path = tmp_path / "set.pt"
    torch.save(make_head(tmp_path), path)

    # Force row-dependent roundoff in both stages independent of BLAS or CPU.
    nearby = torch.nextafter(torch.tensor(1.0), torch.tensor(2.0))
    monkeypatch.setattr(scorers, "score", lambda *args: torch.tensor([1.0, nearby, nearby]))
    monkeypatch.setattr(SetHead, "forward", lambda self, features: torch.tensor([[1.0, nearby]]))

    first = cross_scorer(tmp_path, "cpu")
    final = cross_scorer(tmp_path, "cpu", set_head=path)
    texts = ["a", "a", "b"]
    assert first("q", texts)["score"].tolist() == [1.0, 1.0, nearby.item()]
    assert final("q", texts[:2])["score"].tolist() == [1.0, 1.0]

    cascade = scorers.cascade_scorer(first, final, 2, first_weight=0.25, retrieval_weight=0.125)
    assert cascade("q", texts)["score"].tolist() == [3.0, 2.0, 1.0]
