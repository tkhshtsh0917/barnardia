"""Exercise the published review workflow against the installed package."""

import json
import re
import shlex
from hashlib import sha256
from pathlib import Path

import pytest

from barnardia.bench.annotation import JudgmentSession
from barnardia.cli import main


def reports(root: Path, gains: list[list[int | None]], depth: int) -> tuple[Path, Path, Path]:
    paths = tuple(root / name for name in ("panel.jsonl", "before.json", "after.json"))
    panel, left, right = paths
    rows, rankings = [], []
    for i, labels in enumerate(gains):
        docs = [dict(id=j, text=str(j), gain=value) for j, value in enumerate(labels)]
        rows.append(dict(id=i, split="train", query=f"query {i}", candidates=docs))
        result = dict(ids=list(range(depth)), complete=True)
        rankings.append(dict(id=i, seconds=0, result=result))

    panel.write_bytes(b"".join(json.dumps(row).encode() + b"\n" for row in rows))
    report = dict(panel_sha256=sha256(panel.read_bytes()).hexdigest(), rows=rankings)
    for path in (left, right):
        path.write_bytes(json.dumps(report).encode())

    return paths


@pytest.mark.parametrize("depth", [3, 6])
def test_guide_resumes_and_compares_the_same_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], depth: int
) -> None:
    guide = Path(__file__).resolve().parents[1] / "docs/training.md"
    section = guide.read_text(encoding="utf-8").split("## Collect single-document judgments\n")[1]
    example = section.split("\n### ")[0]
    start, resume = re.findall(r"```python\n(.*?)```", example, flags=re.DOTALL)
    (command,) = re.findall(r"```sh\n(.*?)```", example, flags=re.DOTALL)

    monkeypatch.chdir(tmp_path)
    reports(tmp_path, [[0, None, 0, 1, 0, 0]], depth)
    scope = {}
    exec(start, scope)
    (task,) = scope["tasks"]
    Path("answers.json").write_bytes(json.dumps([dict(task, gain=0)]).encode())

    exec(resume, scope)
    assert scope["session"].next_batch() == []
    args = shlex.split(command.replace("\\\n", " "))
    assert args[0] == "barnardia"
    main(args[1:])

    report = json.loads(capsys.readouterr().out)
    assert report["judgments"]["applied"] == 1
    for side in ("baseline", "candidate"):
        assert report["rows"][0]["headroom"][side]["status"] == "no_alternative"


def test_protect_counts_sampled_questions_including_complete_windows(tmp_path: Path) -> None:
    paths = reports(tmp_path, [[1, 0, 0], [1, None, None], [0, None, None]], 3)
    session = JudgmentSession(*paths, cutoff=3)

    tasks = session.training_batch(3, protect=1, seed=21)
    assert [t["query"] for t in tasks] == ["query 2", "query 2"]
    assert len(session.training_batch(3, protect=2, seed=21)) == 4

    windows, skipped = session.training_windows(3)
    assert [w["id"] for w in windows] == [0]
    assert skipped == {"unjudged": 2}
