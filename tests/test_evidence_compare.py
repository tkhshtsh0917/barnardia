"""Exercise the reader comparison recipe against real saved rankings."""

import json
import runpy
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from typing import IO, Any

import pytest

from barnardia.bench.compare import main

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
SCRIPT = EXAMPLES / "evidence_compare.py"
recipe = runpy.run_path(str(SCRIPT))


@pytest.fixture
def demo(tmp_path: Path) -> dict:
    subprocess.run([sys.executable, "-I", str(EXAMPLES / "external_rankings.py")], cwd=tmp_path, check=True)
    return json.loads((EXAMPLES / "evidence.json").read_bytes())


def report(root: Path, spec: dict, *, sign: bool = True) -> list[dict]:
    if sign:
        for run in spec["runs"]:
            for label, row in zip(spec["labels"], run["rows"], strict=True):
                row["record_sha256"] = recipe["fingerprint"](spec, run, label, row)

    manifest = root / "reader.json"
    manifest.write_text(json.dumps(spec))
    return recipe["compare"](root / "questions.jsonl", manifest)["runs"]


def test_reference_example_and_cli_agree(tmp_path: Path, demo: dict) -> None:
    before, after = report(tmp_path, demo, sign=False)
    assert before["correct"] == before["covered"] == before["citation_failures"] == 1
    assert before["grounded"] == 0
    assert after["grounded_rate"] == 1

    output = tmp_path / "ranking"
    main(
        [
            "--kind",
            "compare",
            "--baseline",
            str(tmp_path / "before.json"),
            "--candidate",
            str(tmp_path / "after.json"),
            "--cutoff",
            "2",
            "--output",
            str(output),
            str(tmp_path / "questions.jsonl"),
        ]
    )
    original = json.loads(output.read_bytes())
    assert before["ndcg"] == original["baseline"]["metrics"]["ndcg"]["mean"]

    command = [sys.executable, "-I", str(SCRIPT), "questions.jsonl", "reader.json"]
    for _ in range(2):
        payload = subprocess.check_output(command, cwd=tmp_path)
        assert json.loads(payload)["runs"] == [before, after]
        assert b"Lemon" not in payload
        assert b"apple" not in payload


def test_legacy_ranked_report_and_omitted_claim(tmp_path: Path, demo: dict) -> None:
    run = demo["runs"][0]
    path = tmp_path / run["report"]
    legacy = dict(
        panel_sha256=demo["panel_sha256"],
        rows=[dict(id=1, seconds=0.1, result=dict(ids=["a", "b"], complete=True))],
    )
    path.write_text(json.dumps(legacy))
    run["report_sha256"] = sha256(path.read_bytes()).hexdigest()
    assert report(tmp_path, demo)[0]["ndcg"] == pytest.approx(0.63092975)

    demo["labels"][0]["requirements"].append(dict(name="missing", alternatives=[]))
    with pytest.raises(ValueError, match="judgment"):
        report(tmp_path, demo)


def test_multiple_sources_or_an_alternative(tmp_path: Path, demo: dict) -> None:
    first, second = demo["runs"][0]["rows"][0]["excerpts"]
    options = demo["labels"][0]["requirements"][0]["alternatives"]
    options[:] = [[first, second]]
    vote = demo["runs"][1]["rows"][0]["claims"]["fruit"]
    assert report(tmp_path, demo)[1]["grounded"] == 0

    vote["citations"] = [2, 1]
    assert report(tmp_path, demo)[1]["grounded"] == 1
    vote["citations"] = [1]
    options.append([second])
    assert report(tmp_path, demo)[1]["grounded"] == 1

    options.clear()
    run = report(tmp_path, demo)[1]
    assert run["answerable"] == 1
    assert run["covered"] == run["grounded"] == 0


@pytest.mark.parametrize("refs", [[], [2], [0], [1, 1], [1, 3], [-1]])
def test_invalid_or_insufficient_citations(tmp_path: Path, demo: dict, refs: list) -> None:
    demo["runs"][1]["rows"][0]["claims"]["fruit"]["citations"] = refs
    run = report(tmp_path, demo)[1]
    assert run["citation_failures"] == 1
    assert run["grounded"] == 0


@pytest.mark.parametrize("status", ["failed", "unjudged", "abstained"])
def test_failures_stay_in_denominator(tmp_path: Path, demo: dict, status: str) -> None:
    row = demo["runs"][1]["rows"][0]
    row.update(status=status, claims=None, answer=None if status == "failed" else "Unknown")
    run = report(tmp_path, demo)[1]
    assert run[status] == 1
    assert run["grounded_rate"] == 0

    demo["labels"][0]["requirements"] = []
    demo["runs"][0]["rows"][0]["claims"] = None
    before, after = report(tmp_path, demo)
    assert before["unsupported_answers"] == 1
    assert after["grounded_rate"] is None
    assert after["correct_abstentions"] == int(status == "abstained")


@pytest.mark.parametrize(
    ("field", "value"),
    [("id", "1"), ("tokens", 65), ("tokens", True), ("seconds", float("inf")), ("status", "other")],
)
def test_invalid_reader_metadata(tmp_path: Path, demo: dict, field: str, value: object) -> None:
    demo["runs"][0]["rows"][0][field] = value
    with pytest.raises(ValueError, match="ID mismatch|integer|JSON|reader status"):
        report(tmp_path, demo)


def test_mismatched_binding_and_display(tmp_path: Path, demo: dict) -> None:
    row = demo["runs"][0]["rows"][0]
    row["excerpts"].reverse()
    with pytest.raises(ValueError, match="record mismatch"):
        report(tmp_path, demo, sign=False)
    with pytest.raises(ValueError, match="prompt mismatch"):
        report(tmp_path, demo)

    row["excerpts"][1]["end"] = 600
    with pytest.raises(ValueError, match="integer"):
        report(tmp_path, demo)
    demo["runs"][0]["report"] = "after.json"
    with pytest.raises(ValueError, match="ranking fingerprint"):
        report(tmp_path, demo)


def test_same_words_in_wrong_version_or_range_do_not_count() -> None:
    question = dict(
        id=1, query="Due?", candidates=[dict(id=1, text="12 May, 12 May"), dict(id="1", text="12 May")]
    )
    quote = dict(id=1, start=0, end=6)
    requirement = dict(name="date", alternatives=[[quote]])
    label = dict(id=1, requirements=[requirement])
    requirements = recipe["requirements"]

    for excerpt in [dict(id=1, start=8, end=14), dict(id="1", start=0, end=6)]:
        _, needs = requirements(label, question, [excerpt])
        assert not needs["date"]

    _, needs = requirements(label, question, [quote])
    assert needs["date"]


def test_truncation_and_incomplete_rankings(tmp_path: Path, demo: dict) -> None:
    run = demo["runs"][1]
    path = tmp_path / run["report"]
    data = json.loads(path.read_bytes())
    data["rows"] = [dict(id=1, seconds=None, result=dict(ids=["b", "a"], complete=False, reason="timeout"))]
    path.write_text(json.dumps(data))
    run["report_sha256"] = sha256(path.read_bytes()).hexdigest()
    result = report(tmp_path, demo)[1]
    assert result["incomplete"] == 1
    assert result["grounded"] == 0

    row = run["rows"][0]
    row["excerpts"][0]["end"] = 3
    prompt = "\n".join([demo["settings"]["instruction"], "Which fruit is citrus?", "[1] lem", "[2] apple"])
    row["prompt_sha256"] = sha256(prompt.encode()).hexdigest()
    result = report(tmp_path, demo)[1]
    assert result["missing_requirements"] == [[0]]
    assert result["covered"] == 0


def test_failure_before_dispatch_preserves_denominator(tmp_path: Path, demo: dict) -> None:
    row = demo["runs"][0]["rows"][0]
    row.update(status="failed", claims=None, answer=None, tokens=0)
    with pytest.raises(ValueError, match="integer"):
        report(tmp_path, demo)

    prompt = demo["settings"]["instruction"] + "\nWhich fruit is citrus?"
    row.update(excerpts=[], prompt_sha256=sha256(prompt.encode()).hexdigest())
    result = report(tmp_path, demo)[0]
    assert result["answerable"] == result["failed"] == 1
    assert result["grounded_rate"] == 0
    assert result["missing_requirements"] == [[0]]

    row.update(status="abstained", answer="I don't know")
    with pytest.raises(ValueError, match="integer"):
        report(tmp_path, demo)


def test_extra_assertion_is_bound_to_the_vote(tmp_path: Path, demo: dict) -> None:
    row = demo["runs"][1]["rows"][0]
    row.update(answer="Lemon [1]. It was grown in Italy.", unsupported_extra_claims=True)
    result = report(tmp_path, demo)[1]

    assert result["covered"] == result["correct"] == result["citation_failures"] == 1
    assert result["grounded"] == 0
    row["unsupported_extra_claims"] = False
    with pytest.raises(ValueError, match="record mismatch"):
        report(tmp_path, demo, sign=False)
    assert report(tmp_path, demo)[1]["grounded"] == 1

    row["claims"]["extra"] = dict(correct=False, supported=False, citations=[])
    with pytest.raises(ValueError, match="judgment"):
        report(tmp_path, demo)


@pytest.mark.parametrize("value", [1, None, "false"])
def test_extra_assertions_need_a_boolean(tmp_path: Path, demo: dict, value: object) -> None:
    row = demo["runs"][1]["rows"][0]
    row["unsupported_extra_claims"] = value

    with pytest.raises(ValueError, match="unsupported_extra_claims"):
        report(tmp_path, demo)


def test_extra_assertions_only_apply_to_judged_answers(tmp_path: Path, demo: dict) -> None:
    row = demo["runs"][0]["rows"][0]
    row.update(status="abstained", claims=None, unsupported_extra_claims=False)
    with pytest.raises(ValueError, match="unsupported_extra_claims"):
        report(tmp_path, demo)

    demo["labels"][0]["requirements"] = []
    row.update(status="answered")
    with pytest.raises(ValueError, match="unsupported_extra_claims"):
        report(tmp_path, demo)


def test_blank_response_is_a_failure_after_dispatch(tmp_path: Path, demo: dict) -> None:
    row = demo["runs"][1]["rows"][0]
    row.update(status="abstained", claims=None, answer="  ")
    with pytest.raises(ValueError, match="nonblank answer"):
        report(tmp_path, demo)

    row.update(status="failed", answer=None)
    result = report(tmp_path, demo)[1]
    assert result["failed"] == result["covered"] == 1
    assert result["correct_abstentions"] == result["grounded_rate"] == 0


def test_candidate_text_required_even_outside_display() -> None:
    question = dict(id=1, query="Due?", candidates=[dict(id="a", text="May"), dict(id="b", text="")])
    label = dict(id=1, requirements=[])

    with pytest.raises(ValueError, match="every candidate"):
        recipe["requirements"](label, question, [dict(id="a", start=0, end=3)])


def test_demo_keeps_lf_under_crlf_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    original = Path.open

    def crlf_default(path: Path, mode: str = "r", **options: Any) -> IO:
        if path.name == "questions.jsonl" and "b" not in mode:
            options.setdefault("newline", "\r\n")
        return original(path, mode, **options)

    monkeypatch.chdir(tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", crlf_default)
        runpy.run_path(str(EXAMPLES / "external_rankings.py"))["main"]()
    panel = (tmp_path / "questions.jsonl").read_bytes()

    assert panel.endswith(b"\n")
    assert b"\r" not in panel
    assert sha256(panel).hexdigest() == json.loads((EXAMPLES / "evidence.json").read_bytes())["panel_sha256"]
