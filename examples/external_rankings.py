"""Run two external rankers on a synthetic panel and export their reports."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

from barnardia.bench.external import write_external_report


def main() -> None:
    """Create fresh inputs in the working directory."""
    panel = Path("questions.jsonl")
    docs = [dict(id="a", text="apple", gain=0), dict(id="b", text="lemon", gain=1)]
    # The evidence example binds this exact panel, including its final LF.
    with panel.open("x", encoding="utf-8", newline="\n") as stream:
        print(json.dumps(dict(id=1, query="Which fruit is citrus?", candidates=docs)), file=stream)

    # Capture this with the predictions, before the panel can change.
    digest = sha256(panel.read_bytes()).hexdigest()
    source = dict(panel_sha256=digest, preprocessing="plain text", max_tokens=None)

    ordered = [{"id": 1, "ids": ["a", "b"], "complete": True}]
    write_external_report(panel, ordered, Path("before.json"), model="input order", revision="1", **source)

    scores = [{"id": "b", "score": 0.9}, {"id": "a", "score": 0.1}]
    write_external_report(
        panel, [{"id": 1, "scores": scores}], Path("after.json"), model="fruit", revision="2", **source
    )


if __name__ == "__main__":
    main()
