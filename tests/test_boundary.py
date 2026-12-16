"""Verify the same shortlist in native execution and report reconstruction."""

import argparse
import math
import random

import pytest
import torch

from barnardia.bench.artifacts import read_shortlist
from barnardia.rerank.boundary import Boundary
from barnardia.rerank.cascade_options import add_weights, validate_weights
from barnardia.rerank.scorers import cascade_scorer


def test_cascade_and_report_preserve_the_same_prefix() -> None:
    scores = [1.0, 1.5, 1.75, 1.9]
    ids = list("abcd")
    calls = []
    policy = Boundary.parse("1,3,0,0")

    def first(query, texts):
        return {"score": torch.tensor(scores)}

    def final(query, texts):
        calls.append(texts)
        return {"score": torch.tensor([0.0, 1.0])}

    run = cascade_scorer(first, final, 2, retrieval_weight=1.0, boundary=policy)
    order = run("q", ids)["score"].argsort(descending=True).tolist()
    assert calls == [["a", "c"]]
    assert order == [2, 0, 1, 3]

    prior = {"ids": ids, "scores": {"score": scores}}
    assert read_shortlist(order, ids, 2, prior, True, "q", True, 1.0, policy) == [0, 2]
    with pytest.raises(ValueError, match="disagrees"):
        read_shortlist(order, ids, 2, prior, True, "q", True, 1.0)


def test_reference_order_with_ties_and_truncated_bands() -> None:
    rng = random.Random(51)
    for size in range(11, 101):
        scores = [rng.randint(-5, 5) for _ in range(size)]
        initial = sorted(range(size), key=lambda i: 0.25 * math.log2(i + 1) - scores[i])
        adjusted = initial.copy()
        adjusted[8:16] = sorted(
            initial[8:16], key=lambda i: 0.5 * math.log2(i + 1) - scores[i] - (i in initial[:10])
        )
        assert Boundary(8, 16, 0.5, 1).order(scores, 10, 0.25) == adjusted


@pytest.mark.parametrize("value", ["1,2,0,0", "2,4,1,0", "1,3,nan,0", "1,3,0,-1", "1,2"])
def test_invalid_cli_policy(value: str) -> None:
    parser = argparse.ArgumentParser()
    add_weights(parser)
    parser.set_defaults(final_model="final", shortlist=2)

    with pytest.raises(SystemExit):
        validate_weights(parser, parser.parse_args(["--boundary", value]))


def test_legacy_report_and_corrupt_policy() -> None:
    assert Boundary.from_report({"shortlist": 2}) is None
    with pytest.raises(ValueError, match="boundary"):
        Boundary.from_report({"shortlist": 2, "boundary": {"weight": 1}})
