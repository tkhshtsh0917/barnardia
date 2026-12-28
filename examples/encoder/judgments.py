"""Run a synthetic blind review with two rankings and print a training window as JSONL."""

import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from barnardia.bench.annotation import JudgmentSession


def example(root: Path) -> list[dict]:
    """Use a temporary training split and simulate a reviewer who recognizes citrus."""
    panel, left, right, answers = [root / name for name in ("panel", "left", "right", "answers")]
    docs = [dict(id=i, text=text, gain=None) for i, text in enumerate(["apple", "lemon", "pear"])]
    row = dict(id="fruit", split="train", query="Which fruit is citrus?", candidates=docs)
    panel.write_bytes(json.dumps(row).encode())
    digest = sha256(panel.read_bytes()).hexdigest()

    for path, order in ((left, [0, 1, 2]), (right, [1, 0, 2])):
        result = dict(ids=order, complete=True)
        report = dict(panel_sha256=digest, rows=[dict(id="fruit", seconds=0, result=result)])
        path.write_bytes(json.dumps(report).encode())

    records = []
    session = JudgmentSession(panel, left, right, cutoff=3)
    while tasks := session.next_batch() or session.training_batch(3, protect=1, seed=21):
        records.extend(dict(t, gain=int(t["text"] == "lemon")) for t in tasks)
        answers.write_bytes(json.dumps(records).encode())
        session = JudgmentSession(panel, left, right, cutoff=3, answers=answers)

    return session.training_windows(3)[0]


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        for item in example(Path(folder)):
            print(json.dumps(item))
