"""Export a trained cross-encoder checkpoint as a Transformers model directory."""

import argparse
from pathlib import Path

from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .checkpoint import restore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("model", "checkpoint", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args()
    model = AutoModelForSequenceClassification.from_pretrained(args.model, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    restore(model, args.checkpoint)
    args.output.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)


if __name__ == "__main__":
    main()
