"""Test Decoder data and output contracts without loading external weights."""

import json
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def decoder_command(decoder_recipe, monkeypatch):
    mx, _, _ = decoder_recipe
    command = import_module("train_qwen35")
    fit = import_module("first_fit")
    panels = import_module("first_panel")
    scorer = SimpleNamespace(
        tokenizer=object(),
        prefix=lambda tokens: tokens,
        logits=lambda _prefix, _ids: mx.array([1.0, 2.0, 0.0]),
    )
    monkeypatch.setattr(panels, "encode_window", Mock(return_value=(mx.array([[1, 2]]), mx.array([4, 5, 6]))))
    for module in (command, fit):
        monkeypatch.setattr(module, "FirstScorer", Mock(return_value=scorer))
        monkeypatch.setattr(module, "fingerprint", Mock(return_value="base"))
    return command, fit


def question(row_id, query, gains, **extra):
    return dict(
        id=row_id,
        query=query,
        candidates=[
            dict(id=str(index), text=f"Document {index}", gain=gain) for index, gain in enumerate(gains)
        ],
        **extra,
    )


def write_panel(path, *rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def test_benchmark_scores_a_panel_without_positives(decoder_command, tmp_path):
    command, _ = decoder_command
    panel = write_panel(tmp_path / "panel.jsonl", question("q1", "query", [0, 0, 0]))
    output = tmp_path / "scores.json"
    command.score(
        SimpleNamespace(
            model=tmp_path / "model",
            panel=panel,
            adapter=None,
            max_tokens=64,
            warmup_panel=None,
            format="benchmark",
            output=output,
        )
    )

    [row] = json.loads(output.read_text())["rows"]
    assert row["ids"] == ["0", "1", "2"]
    assert row["scores"] == {"score": [1.0, 2.0, 0.0]}


@pytest.mark.parametrize(
    ("validation_query", "validation_id"), [("  ＡＢＣ question ", "different"), ("other", "train")]
)
def test_training_rejects_overlap_by_normalized_question_or_id(
    decoder_command, tmp_path, validation_query, validation_id
):
    _, fit = decoder_command
    train = write_panel(tmp_path / "train.jsonl", question("train", "abc question", [1, 0, 0]))
    validation = write_panel(tmp_path / "val.jsonl", question(validation_id, validation_query, [0, 1, 0]))
    output = tmp_path / "run"
    args = SimpleNamespace(
        model=tmp_path / "model",
        train_panel=train,
        validation_panel=validation,
        seed=42,
        max_tokens=64,
        output=output,
        objectives=["listwise"],
    )
    with pytest.raises(ValueError, match="disjoint by ID and normalized text"):
        fit.train(args)
    assert not output.exists()


def test_training_skips_only_validation_questions_without_pool_positives(
    decoder_command, monkeypatch, tmp_path
):
    _, fit = decoder_command
    train = write_panel(tmp_path / "train.jsonl", question("train", "training query", [1, 0, 0]))
    empty = question("zero", "zero positives question", [0, 0, 0], pool_positives=0)
    missed = question("missed", "shortlist missed the positives", [0, 0, 0], pool_positives=2)
    validation = write_panel(tmp_path / "val.jsonl", empty)
    output = tmp_path / "run"
    args = SimpleNamespace(
        model=tmp_path / "model",
        train_panel=train,
        validation_panel=validation,
        seed=42,
        max_tokens=64,
        output=output,
        objectives=["listwise"],
        learning_rate=0.001,
        set_size=2,
    )
    with pytest.raises(ValueError, match="validation requires at least one question with a known positive"):
        fit.train(args)
    assert not output.exists()

    write_panel(validation, empty, missed)
    monkeypatch.setattr(fit, "collect", lambda _scorer, rows: rows)
    train_arm = Mock()
    monkeypatch.setattr(fit, "train_arm", train_arm)
    fit.train(args)

    [eligible] = train_arm.call_args.args[4]
    assert eligible.id == "missed"
    assert fit.ndcg([0, 1, 2], eligible) == 0.0


@pytest.mark.parametrize("format", ["jsonl", "benchmark"])
def test_failed_scoring_leaves_destination_available_for_retry(
    decoder_command, monkeypatch, tmp_path, format
):
    command, _ = decoder_command
    panel = write_panel(
        tmp_path / "panel.jsonl",
        question("q1", "first query", [1, 0, 0]),
        question("q2", "second query", [1, 0, 0]),
    )
    output = tmp_path / "scores"
    args = SimpleNamespace(
        model=tmp_path / "model",
        panel=panel,
        adapter=None,
        max_tokens=64,
        warmup_panel=None,
        format=format,
        output=output,
    )
    original = command.score_window

    def fail_on_second_window(scorer, row):
        if row.id == "q2":
            raise RuntimeError("forward failed")
        return original(scorer, row)

    with monkeypatch.context() as temporary:
        temporary.setattr(command, "score_window", fail_on_second_window)
        with pytest.raises(RuntimeError, match="forward failed"):
            command.score(args)
    assert not output.exists()
    assert list(tmp_path.iterdir()) == [panel]

    command.score(args)
    content = output.read_text()
    rows = (
        json.loads(content)["rows"]
        if format == "benchmark"
        else [json.loads(line) for line in content.splitlines()]
    )
    assert [row["id"] for row in rows] == ["q1", "q2"]
    with pytest.raises(FileExistsError):
        command.score(args)
    assert output.read_text() == content


def test_scoring_does_not_replace_a_concurrent_output(decoder_command, tmp_path):
    command, _ = decoder_command
    output = tmp_path / "scores"

    def publish() -> None:
        with command.score_output(output) as staged:
            staged.write("losing writer\n")
            output.write_text("winning writer\n")

    with pytest.raises(FileExistsError):
        publish()
    assert output.read_text() == "winning writer\n"
    assert list(tmp_path.iterdir()) == [output]
