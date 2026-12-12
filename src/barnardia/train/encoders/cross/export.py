"""Export a trained cross-encoder checkpoint as a Transformers model directory."""

import argparse
from pathlib import Path

from transformers import AutoTokenizer

from .checkpoint import load_inference_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("model", "checkpoint", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args()
    model = load_inference_model(args.model, args.checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    args.output.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)


if __name__ == "__main__":
    main()
