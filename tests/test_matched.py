"""Check matched window construction and distillation alignment."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import torch

from barnardia.train.distillation import read_teacher, teacher_distribution
from barnardia.train.features.matched import STRATUM_RATIOS, extract, make_windows, match


def test_windows_keep_two_positives_and_six_negatives_per_band():
    data = {
        "query": torch.ones(1, 1),
        "docs": torch.arange(29, -1, -1, dtype=torch.float32).view(1, 30, 1),
        "labels": torch.tensor([[1.0, 1.0, 1.0] + [0.0] * 27]),
        "qids": ["qa"],
        "doc_ids": [list(range(30))],
    }
    windows = make_windows(data)

    selected = extract(data, windows[(0, 0)])

    assert selected["labels"].sum() == 2
    assert selected["docs"].shape[1] == 20
    ids = selected["doc_ids"][0]
    assert ids == sorted(ids)
    assert [sum(start <= item < start + 9 for item in ids) for start in (3, 12, 21)] == [6, 6, 6]


def test_match_keeps_the_same_stratum_proportions():
    windows = {
        name: {(0, 0): list(range(3 * ratio)), (0, 1): list(range(2 * ratio))}
        for name, ratio in STRATUM_RATIOS.items()
    }
    windows["test"][(0, 1)] = [0, 1, 2]
    chosen, strata = match(windows)

    assert strata["(0, 1)"]["units"] == 1
    assert {name: len(values) for name, values in chosen.items()} == {"train": 12, "validation": 4, "test": 8}


def test_teacher_requires_candidate_order_to_match():
    with TemporaryDirectory() as features, TemporaryDirectory() as teacher:
        path = Path(features) / "train.pt"
        torch.save(dict(qids=["qa"], doc_ids=[["a", "b"]], labels=torch.zeros(1, 2)), path)
        torch.save(
            dict(qids=["qa"], doc_ids=[["b", "a"]], scores=torch.zeros(1, 2)), Path(teacher) / "train.pt"
        )
        with pytest.raises(ValueError, match="teacher scores do not match"):
            read_teacher(Path(features), Path(teacher), "train")


def test_teacher_reader_rejects_legacy_scores_with_misaligned_rows(tmp_path: Path) -> None:
    features = tmp_path / "features"
    teacher = tmp_path / "teacher"
    features.mkdir()
    teacher.mkdir()
    manifest = {"qids": ["q1", "q2"], "doc_ids": [["a"], ["b", "c", "d"]]}
    torch.save(dict(manifest, labels=torch.tensor([[0, 1], [1, 0]])), features / "train.pt")
    torch.save(dict(manifest, scores=torch.ones(2, 2)), teacher / "train.pt")

    with pytest.raises(ValueError, match="candidate manifest does not match labels"):
        read_teacher(features, teacher, "train")


def test_teacher_distribution_ignores_query_scale_and_shift():
    logits = torch.tensor([[2.0, 8.0, 11.0]])
    torch.testing.assert_close(teacher_distribution(logits), teacher_distribution(3 * logits + 9))
    torch.testing.assert_close(teacher_distribution(torch.zeros_like(logits)), torch.full_like(logits, 1 / 3))


def test_teacher_distribution_preserves_large_finite_rows() -> None:
    logits = torch.tensor([[2e38, 2e38, 2e38], [-3e38, 0.0, 3e38]])
    expected = teacher_distribution(torch.tensor([[0.0, 0.0, 0.0], [-1.0, 0.0, 1.0]]))

    torch.testing.assert_close(teacher_distribution(logits), expected)


def test_teacher_distribution_is_a_frozen_target() -> None:
    logits = torch.tensor([[0.0, 0.6, 0.9]], requires_grad=True)

    assert not teacher_distribution(logits).requires_grad
