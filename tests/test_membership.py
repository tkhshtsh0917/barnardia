"""Exercise membership comparisons across typed IDs, cutoffs and missing data."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import pytest

from barnardia.bench.artifacts import Artifact, Ranking
from barnardia.bench.membership import add_membership, membership
from barnardia.cli import main

DOCS = [
    {"id": key, "text": "private passage", "gain": gain}
    for key, gain in ((1, 0), ("1", 1), ("other", None), ("kept", 1))
]


def test_membership_is_directional_but_overlap_is_symmetric() -> None:
    forward = membership(DOCS, {0, 2, 3}, {1, 3})
    reverse = membership(DOCS, {1, 3}, {0, 2, 3})

    assert forward["common"] == reverse["common"] == 1
    assert forward["jaccard"] == reverse["jaccard"] == 0.25
    assert (
        forward["removed"]
        == reverse["added"]
        == {
            "ids": [1, "other"],
            "positive": 0,
            "negative": 1,
            "unjudged": 1,
        }
    )
    assert (
        forward["added"]
        == reverse["removed"]
        == {
            "ids": ["1"],
            "positive": 1,
            "negative": 0,
            "unjudged": 0,
        }
    )
    assert membership(DOCS, set(), set())["jaccard"] is None


def test_exclude_incomplete_and_distinguish_unavailable_shortlists() -> None:
    panel = [{"candidates": DOCS}] * 3
    report = {"rows": [{}, {}, {}], "cutoff": 2}
    left = Ranking([0, 1], None, True, [0, 1, 2])
    right = Ranking([1, 0], None, True, [0, 1, 3])
    metadata = {"shortlist_source": "first_stage_report"}
    baseline = Artifact([left] * 3, metadata, {})
    candidate = Artifact(
        [right, Ranking([], None, False, None), Ranking([2, 3], None, False, None)], metadata, {}
    )
    add_membership(report, panel, baseline, candidate)

    summary = report["membership"]
    assert summary["incomplete_queries"] == 2
    assert summary["short_queries"] == 1
    assert summary["top_k"]["mean_jaccard"] == 1
    assert summary["shortlist"]["mean_jaccard"] == 0.5
    assert summary["shortlist"]["removed"]["unjudged"] == 1
    assert summary["shortlist"]["added"]["positive"] == 1
    assert summary["shortlist"]["unavailable"] == 2
    assert report["rows"][1]["membership"]["top_k"] is None


@pytest.mark.parametrize(("shortlist", "similarity"), [(3, 0.5), (5, 1.0)])
def test_cli_requires_verified_first_stages_and_preserves_legacy_output(
    tmp_path: Path, capsys, shortlist: int, similarity: float
) -> None:
    panel = tmp_path / "panel.jsonl"
    panel.write_text(json.dumps({"id": 1, "query": "q", "candidates": DOCS}))
    meta = {"panel_sha256": sha256(panel.read_bytes()).hexdigest(), "model_sha256": "f" * 64, "device": "cpu"}
    args = ["bench", "--kind", "compare", str(panel), "--cutoff", "2", "--diagnostics"]
    prior = []
    for side, ids, scores in (
        ("baseline", [1, "1", "kept"], [4, 3, 1, 2]),
        ("candidate", ["other", "1", "kept"], [0, 3, 4, 2]),
    ):
        if shortlist >= len(DOCS):
            ids = [*ids, *(doc["id"] for doc in DOCS if doc["id"] not in ids)]

        result = {"ids": ids, "complete": True}
        row = {
            "id": 1,
            "seconds": 1,
            "result": result,
            "scored_pairs": 7 if shortlist < len(DOCS) else len(DOCS),
        }
        path = tmp_path / side
        path.write_text(json.dumps(dict(meta, kind="local", shortlist=shortlist, rows=[row])))
        args.extend(["--" + side, str(path)])

        stage = tmp_path / (side + "-first")
        row = {"id": 1, "seconds": 1, "ids": [d["id"] for d in DOCS], "scores": {"score": scores}}
        stage.write_text(json.dumps(dict(meta, kind="cross", rows=[row])))
        prior.extend(["--" + side + "-first", str(stage)])

    main(args)
    old = json.loads(capsys.readouterr().out)
    main([*args, "--membership"])
    report = json.loads(capsys.readouterr().out)
    assert report.pop("membership")["shortlist"]["queries"] == 0
    change = report["rows"][0].pop("membership")
    assert change["top_k"]["jaccard"] == pytest.approx(1 / 3)
    assert change["shortlist"] is None
    assert report == old

    main([*args, "--membership", *prior])
    verified = json.loads(capsys.readouterr().out)
    assert verified["membership"]["shortlist"]["mean_jaccard"] == similarity
    assert "private passage" not in str(verified)
    with pytest.raises(SystemExit):
        main([*args, "--membership", "--review-only"])


def test_short_incomplete_results_must_pass_report_validation(tmp_path: Path, capsys) -> None:
    panel = tmp_path / "panel.jsonl"
    panel.write_text(json.dumps({"id": 1, "query": "q", "candidates": DOCS}))
    path = tmp_path / "result.json"
    args = [
        "bench",
        "--kind",
        "compare",
        str(panel),
        "--cutoff",
        "2",
        "--membership",
        "--baseline",
        str(path),
        "--candidate",
        str(path),
    ]
    row = {"id": 1, "seconds": 1, "result": {"ids": [], "complete": False}}
    report = {"panel_sha256": sha256(panel.read_bytes()).hexdigest(), "rows": [row]}
    path.write_text(json.dumps(report))

    with pytest.raises(SystemExit):
        main(args)
    assert "does not support the requested cutoff" in capsys.readouterr().err

    path.write_text(json.dumps(dict(report, kind="local")))
    main(args)
    summary = json.loads(capsys.readouterr().out)["membership"]
    assert summary["short_queries"] == summary["incomplete_queries"] == 1
    assert summary["top_k"]["queries"] == 0
    assert summary["top_k"]["mean_jaccard"] is None
