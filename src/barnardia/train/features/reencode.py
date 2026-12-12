"""Re-encode existing JQaRA manifests without resampling candidates."""

import argparse
import json
from pathlib import Path

import torch

from barnardia.train.encoders.embedding._ruri import load_ruri_encoder
from barnardia.train.encoders.embedding.encoder import LEGACY_POOLING
from barnardia.train.features.jqara import encode, read_groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("features", "encoder", "output"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    metadata = json.loads((args.features / "metadata.json").read_text())
    dev, test = (read_groups(metadata["sources"][split]) for split in ("dev", "test"))
    encoder = load_ruri_encoder(args.encoder, max_length=metadata["max_length"])
    args.output.mkdir(parents=True, exist_ok=False)
    for name, raw in (("train", dev), ("validation", dev), ("test", test)):
        split = torch.load(args.features / f"{name}.pt", weights_only=True)
        groups = []
        for qid, ids in zip(split["qids"], split["doc_ids"], strict=True):
            by_id = {row["passage_row_id"]: row for row in raw[qid]}
            groups.append([by_id[doc_id] for doc_id in ids])
        reencoded = encode(encoder, groups)
        if not torch.equal(reencoded["labels"], split["labels"]):
            raise ValueError(f"labels changed for {name}")
        torch.save(reencoded, args.output / f"{name}.pt")
        print(f"Re-encoded {name}: {len(groups)} queries", flush=True)
    metadata.setdefault("matching_encoder", metadata["encoder"])
    metadata.setdefault("matching_pooling", metadata.get("pooling", LEGACY_POOLING))
    metadata["encoder"] = str(args.encoder)
    metadata["pooling"] = encoder.pooling
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
