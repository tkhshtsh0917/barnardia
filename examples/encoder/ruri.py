"""Recreate the Japanese Ruri v3 preprocessing recipe with the generic encoder."""

import json
from dataclasses import asdict

from barnardia.train import EncoderConfig

recipe = EncoderConfig(
    max_length=96,
    pooling="mean",
    query_prefix="検索クエリ: ",
    document_prefix="検索文書: ",
)

if __name__ == "__main__":
    print(json.dumps(asdict(recipe), ensure_ascii=False, indent=2))
