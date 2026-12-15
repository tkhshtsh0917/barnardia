"""Shared CLI controls for the two stages of local reranking."""

from math import isfinite


def add_weights(parser):
    parser.add_argument(
        "--first-weight",
        type=float,
        default=0.0,
        help="First-stage weight on standardized finalist scores [0, 1)",
    )
    parser.add_argument(
        "--retrieval-weight",
        type=float,
        default=0.0,
        help="Subtract this weight times log2(input rank) before shortlisting. Supply retrieval order.",
    )


def validate_weights(parser, args):
    if not 0 <= args.first_weight < 1 or (args.first_weight and args.final_model is None):
        parser.error("--first-weight requires a cascade and must be in [0, 1)")
    weight = args.retrieval_weight
    if not isfinite(weight) or weight < 0 or (weight and args.final_model is None):
        parser.error("--retrieval-weight requires a cascade and must be finite and nonnegative")
