"""Create a small frozen panel and two synthetic benchmark reports."""

import argparse
import hashlib
import json
from pathlib import Path


def write_example(directory: Path) -> None:
    """Write fixtures into a new directory for the offline comparison guide."""
    directory.mkdir()
    query = {
        "id": "example",
        "query": "What is the deadline?",
        "candidates": [
            {"id": "a", "text": "Earlier draft", "gain": 0},
            {"id": "b", "text": "Current policy", "gain": 1},
            {"id": "c", "text": "Submission instructions", "gain": 1},
        ],
    }
    data = (json.dumps(query) + "\n").encode()
    (directory / "questions.jsonl").write_bytes(data)
    fingerprint = hashlib.sha256(data).hexdigest()

    for name, order in (("baseline", ["a", "b", "c"]), ("candidate", ["b", "c", "a"])):
        row = {"id": "example", "seconds": 0.01, "result": {"ids": order, "complete": True}}
        report = {"panel_sha256": fingerprint, "kind": "local", "rows": [row]}
        (directory / f"{name}.json").write_text(json.dumps(report) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    write_example(parser.parse_args().directory)


if __name__ == "__main__":
    main()
