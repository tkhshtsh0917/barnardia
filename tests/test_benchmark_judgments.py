"""Additional judgments must never change ranked artifacts or replace known gains."""

import json
from hashlib import sha256

import pytest

from barnardia.bench.judgments import supplement
from barnardia.cli import main


@pytest.fixture
def inputs(tmp_path):
    panel = tmp_path / "panel.jsonl"
    docs = [{"id": i, "gain": g} for i, g in [(1, 0), ("1", None), (3, None)]]
    panel.write_text(json.dumps({"id": "q", "candidates": docs}) + "\n")
    digest = sha256(panel.read_bytes()).hexdigest()
    args = [
        "bench",
        "--kind",
        "compare",
        str(panel),
        "--cutoff",
        "3",
        "--samples",
        "100",
        "--headroom",
        "--diagnostics",
    ]

    for side, ids in [("baseline", [1, "1", 3]), ("candidate", ["1", 1, 3])]:
        path = tmp_path / side
        row = {"id": "q", "seconds": 1, "result": {"ids": ids, "complete": True}}
        path.write_text(json.dumps({"panel_sha256": digest, "rows": [row]}))
        args.extend(["--" + side, str(path)])

    return args, tmp_path / "judgments.json", {"panel_sha256": digest, "criterion": "gain", "judgments": []}


def record(doc="1", gain=1):
    return {"query_id": "q", "document_id": doc, "gain": gain}


def test_replay_in_both_rankings(inputs, capsys):
    args, path, data = inputs
    originals = {p: p.read_bytes() for p in path.parent.iterdir()}
    main(args)
    original = json.loads(capsys.readouterr().out)
    assert "judgments" not in original
    assert "next_judgment_id" not in original["rows"][0]["headroom"]["baseline"]

    def replay():
        path.write_text(json.dumps(data))
        main([*args, "--judgments", str(path)])
        return json.loads(capsys.readouterr().out)

    first = replay()["rows"][0]["headroom"]
    assert [first[s]["next_judgment_rank"] for s in ("baseline", "candidate")] == [2, 1]
    assert first["baseline"]["next_judgment_id"] == first["candidate"]["next_judgment_id"] == "1"

    data["judgments"] = [record()]
    updated = replay()
    row = updated["rows"][0]
    assert row["baseline"]["mrr"] == 0.5
    assert row["candidate"]["mrr"] == 1
    assert row["headroom"]["baseline"]["status"] == "can_promote"
    assert row["headroom"]["candidate"]["next_judgment_id"] is None
    assert updated["judgments"]["sha256"] == sha256(path.read_bytes()).hexdigest()

    data["judgments"] = [record(gain=0)]
    assert replay()["rows"][0]["headroom"]["baseline"]["next_judgment_id"] == 3
    data["judgments"].append(record(3))
    a = replay()
    data["judgments"].reverse()
    b = replay()
    assert a["judgments"]["gains_sha256"] == b["judgments"]["gains_sha256"]
    assert a["rows"] == b["rows"]
    assert originals == {p: p.read_bytes() for p in originals}


@pytest.mark.parametrize(
    "change",
    [
        {"panel_sha256": "wrong"},
        {"criterion": "answer"},
        {"judgments": {}},
        {"judgments": [record(), record()]},
        {"judgments": [record(1, 0)]},
        {"judgments": [record(2)]},
        {"judgments": [dict(record(), query_id="other")]},
        *[{"judgments": [record(gain=v)]} for v in [None, False, 1.0, 2]],
        {"judgments": [record(True)]},
        {"judgments": [dict(record(), criterion="other")]},
    ],
)
def test_rejects_invalid_supplements(inputs, change):
    args, path, data = inputs
    path.write_text(json.dumps(data | change))
    with pytest.raises(SystemExit) as exc:
        main([*args, "--judgments", str(path)])
    assert exc.value.code == 2


def test_duplicate_field_and_criterion(inputs):
    _, path, data = inputs
    panel = [{"id": "q", "gain_criterion": "support", "candidates": [{"id": "1", "gain": None}]}]
    path.write_text('{"criterion":"gain",' + json.dumps(data)[1:])
    with pytest.raises(ValueError, match="duplicate"):
        supplement(path, panel, data["panel_sha256"])

    path.write_text(json.dumps(data | {"criterion": "support", "judgments": [record()]}))
    updated, _ = supplement(path, panel, data["panel_sha256"])
    assert updated[0]["candidates"][0]["gain"] == 1
    assert panel[0]["candidates"][0]["gain"] is None


@pytest.mark.parametrize("mode", ["missing-headroom", "review-only", "review-labels"])
def test_invalid_mode_never_publishes_a_report(inputs, mode):
    args, path, data = inputs
    path.write_text(json.dumps(data))
    output = path.with_name("report.json")

    if mode == "missing-headroom":
        args.remove("--headroom")
    elif mode == "review-only":
        args.append("--review-only")
    else:
        args.extend(["--review-labels", str(path)])

    with pytest.raises(SystemExit) as exc:
        main([*args, "--judgments", str(path), "--output", str(output)])
    assert exc.value.code == 2
    assert not output.exists()


def test_scope_by_typed_query_id_and_validate_entire_panel(inputs):
    _, path, data = inputs
    panel = [{"id": q, "candidates": [{"id": "1", "gain": None}]} for q in (1, "1")]
    data["judgments"] = [dict(record(), query_id=1)]
    path.write_text(json.dumps(data))

    updated, provenance = supplement(path, panel, data["panel_sha256"])
    assert [row["candidates"][0]["gain"] for row in updated] == [1, None]
    assert provenance["applied"] == 1

    panel[1]["gain_criterion"] = "sufficiency"
    with pytest.raises(ValueError, match="criterion"):
        supplement(path, panel, data["panel_sha256"])


@pytest.mark.parametrize("order", [(0, 1), (1, 0), (0, 0)])
def test_rejects_repeated_judgment_options(inputs, order, capfd):
    args, path, data = inputs
    empty = path.with_name("empty.json")
    output = path.with_name("comparison.json")
    path.write_text(json.dumps(data | {"judgments": [record()]}))
    empty.write_text(json.dumps(data))
    first, second = [(path, empty)[i] for i in order]

    with pytest.raises(SystemExit) as exc:
        main([*args, "--judgments", str(first), f"--judgments={second}", "--output", str(output)])

    assert exc.value.code == 2
    assert "--judgments" in capfd.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize(
    ("original", "duplicate"),
    [
        ('"id": "q"', '"id": "other", "id": "q"'),
        ('"id": "1"', '"id": 2, "id": "1"'),
        ('"gain": null', '"gain": 1, "gain": null'),
        ('"gain": null', r'"g\u0061in": 1, "gain": null'),
    ],
)
def test_rejects_duplicate_panel_fields_even_with_matching_reports(inputs, original, duplicate, capfd):
    args, path, data = inputs
    panel = path.with_name("panel.jsonl")
    panel.write_text(panel.read_text().replace(original, duplicate, 1))
    data["panel_sha256"] = sha256(panel.read_bytes()).hexdigest()
    path.write_text(json.dumps(data | {"judgments": [record(gain=0)]}))

    for name in ("baseline", "candidate"):
        report = path.with_name(name)
        report.write_text(
            json.dumps(json.loads(report.read_bytes()) | {"panel_sha256": data["panel_sha256"]})
        )

    output = path.with_name("report.json")
    with pytest.raises(SystemExit) as exc:
        main([*args, "--judgments", str(path), "--output", str(output)])

    assert exc.value.code == 2
    assert "duplicate" in capfd.readouterr().err
    assert not output.exists()
