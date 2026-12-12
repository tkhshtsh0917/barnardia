import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from barnardia.bench.cross_encoder import load_panels
from barnardia.train.features import jqara, matched


def write_judged_windows(path, split, queries, width):
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "q_id": f"{split}-{query}",
                    "question": f"{split} question {query}",
                    "passage_row_id": index,
                    "title": "",
                    "text": f"Candidate {index}",
                    "label": int(index < 2),
                }
                for query in range(queries)
                for index in range(width)
            ]
        ),
        path,
    )


class FixtureEncoder:
    max_length = 16
    pooling = "mean"

    def encode(self, texts, *, query=False):
        return torch.ones(len(texts), 2)


def test_jqara_manifest_drives_matched_recipe_and_cross_evaluation():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        dev, test, upstream = (root / f"{name}.parquet" for name in ("dev", "test", "upstream"))
        write_judged_windows(dev, "dev", 512, 50)
        write_judged_windows(test, "test", 332, 100)
        pq.write_table(pa.table({"anc": ["unrelated question"]}), upstream)
        paths = ["--dev", str(dev), "--test", str(test), "--upstream", str(upstream), "--encoder", "encoder"]
        features = root / "features"
        matched_output = root / "matched"
        with (
            patch.object(jqara, "load_ruri_encoder", return_value=FixtureEncoder()),
            patch.object(matched, "load_ruri_encoder", return_value=FixtureEncoder()),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            with patch("sys.argv", ["jqara", *paths, "--output", str(features)]):
                jqara.main()
            manifest = features / "query-splits.json"
            with patch(
                "sys.argv", ["matched", *paths, "--v1-splits", str(manifest), "--output", str(matched_output)]
            ):
                matched.main()
        assert json.loads((features / "metadata.json").read_text())["pooling"] == "mean"
        splits = json.loads(manifest.read_text())
        assert {name: len(qids) for name, qids in splits.items()} == {
            "train": 256,
            "validation": 64,
            "test": 128,
        }
        for name, qids in splits.items():
            saved = torch.load(features / f"{name}.pt", weights_only=True)
            assert saved["qids"] == qids
            matched_split = torch.load(matched_output / f"{name}.pt", weights_only=True)
            assert set(splits["test"]).isdisjoint(matched_split["qids"])
        panels = load_panels(matched_output, features)
        assert panels["matched_test"][2].shape == (180, 20)
        assert panels["unseen_test"][2].shape == (128, 100)
