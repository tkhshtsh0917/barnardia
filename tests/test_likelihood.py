"""Check token alignment independently of any downloaded weights."""

from types import SimpleNamespace

import pytest
import torch

from barnardia.rerank.likelihood import likelihood_scorer, query_tokens


class Bigram(torch.nn.Module):
    def forward(self, input_ids, attention_mask, use_cache):
        assert not use_cache
        assert attention_mask.sum(1).min() >= 2
        return SimpleNamespace(logits=self.table[input_ids])


class Digits:
    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return list(map(int, text))


def test_continuation_boundaries():
    result = query_tokens(lambda s: list(map(ord, s)), "質問", ["本文末", "短"], "→", 5)
    assert result.target == list(map(ord, "質問"))
    assert result.contexts == [list(map(ord, text)) for text in ["本文→", "短→"]]


@pytest.mark.parametrize(
    ("query", "texts", "prompt", "size"),
    [("1", ["2"], "3", 2), (" ", ["2"], "3", 5), ("1", [], "3", 4), ("1", ["2"], "", 5)],
)
def test_reject_invalid_fields(query, texts, prompt, size):
    with pytest.raises(ValueError, match="expected"):
        query_tokens(lambda s: list(map(ord, s)), query, texts, prompt, size)


@pytest.mark.parametrize("query", ["1", "12"])
def test_exact_log_probabilities_with_ragged_contexts(query):
    model = Bigram().eval()
    model.table = torch.tensor([[0.0, 1.0, -2.0], [2.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    score = likelihood_scorer(model, Digits(), prompt="0", max_length=6, batch_size=2)
    logp = model.table.log_softmax(1)
    expected = logp[0, 1] + (logp[1, 2] if len(query) == 2 else 0)

    values = score(query, ["22", "1", "22"])["score"]
    torch.testing.assert_close(values, expected.double().expand(3))

    model.table[0, 1] = torch.nan
    with pytest.raises(ValueError, match="nonfinite"):
        score(query, ["1"])


def test_context_changes_the_score():
    class Trigram(Bigram):
        def forward(self, input_ids, **kwargs):
            return SimpleNamespace(logits=self.table[input_ids.roll(1, 1)])

    model = Trigram().eval()
    model.table = torch.eye(3)
    score = likelihood_scorer(model, Digits(), prompt="0", max_length=5, batch_size=2)
    values = score("1", ["1", "02", "1"])["score"]
    assert values[0] == values[2] > values[1]

    with pytest.raises(ValueError, match="batch size"):
        likelihood_scorer(model, Digits(), prompt="0", max_length=5, batch_size=True)
    model.train()
    with pytest.raises(ValueError, match="evaluation"):
        score("1", ["2"])


@pytest.mark.parametrize(
    ("query", "texts", "prompt"),
    [("1", "12", "0"), ("1", {"2": 1}, "0"), ("1", [None], "0"), (1, ["2"], "0"), ("1", ["2"], None)],
)
def test_reject_invalid_fields_before_tokenizing(query, texts, prompt):
    with pytest.raises(ValueError, match="expected"):
        query_tokens(lambda s: pytest.fail("invalid input reached tokenizer"), query, texts, prompt, 8)


def test_forward_likelihood_scores_to_feedback():
    from barnardia.rerank.feedback import rm3_query

    model = Bigram().eval()
    model.table = torch.eye(3)
    score = likelihood_scorer(model, Digits(), prompt="0", max_length=4)
    values = score("1", ["2", "1"])

    weights = rm3_query(["1"], [["2"], ["1"]], values["score"].tolist())
    assert weights == pytest.approx({"1": 0.8, "2": 0.2})


@pytest.mark.parametrize("field", ["query", "prompt", "document"])
@pytest.mark.parametrize("invalid", [[-100], [False], [1.5], None])
def test_reject_invalid_token_ids_before_scoring(field, invalid):
    def encode(text):
        return invalid if text == field else [0]

    with pytest.raises(ValueError, match="token"):
        query_tokens(encode, "query", ["document"], "prompt", 8)


def test_reject_target_outside_output_vocabulary():
    model = Bigram().eval()
    model.table = torch.eye(3)
    score = likelihood_scorer(model, Digits(), prompt="0", max_length=4)
    with pytest.raises(ValueError, match="vocabulary"):
        score("9", ["1"])


@pytest.mark.parametrize(
    ("dtype", "first", "second"),
    [(torch.float32, 17.0, 19.0), (torch.float32, 104.0, 105.0), (torch.float64, 1.0, 1.00000001)],
)
def test_preserve_distinct_likelihoods_for_confident_or_precise_logits(dtype, first, second):
    class Decoder(torch.nn.Module):
        def forward(self, input_ids, **kwargs):
            logits = torch.zeros(*input_ids.shape, 2, dtype=dtype)
            logits[:, -1, 1] = torch.tensor([first, second], dtype=dtype)
            return SimpleNamespace(logits=logits)

    score = likelihood_scorer(Decoder().eval(), Digits(), prompt="0", max_length=3, batch_size=2)
    values = score("1", ["0", "1"])["score"]
    expected = -torch.log1p(torch.exp(-torch.tensor([first, second], dtype=torch.double)))

    assert values[0] < values[1] < 0
    torch.testing.assert_close(values, expected, atol=0, rtol=1e-6)


@pytest.mark.parametrize(
    ("query", "document", "prompt"), [("91", "1", "0"), ("1", "9", "0"), ("1", "1", "9")]
)
def test_validate_known_input_vocabulary_before_forward(query, document, prompt):
    class Decoder(torch.nn.Module):
        def get_input_embeddings(self):
            return SimpleNamespace(num_embeddings=3)

        def forward(self, **kwargs):
            pytest.fail("invalid input reached decoder")

    score = likelihood_scorer(Decoder().eval(), Digits(), prompt=prompt, max_length=8)
    with pytest.raises(ValueError, match="vocabulary"):
        score(query, [document])


def test_right_padding_never_embeds_a_target_only_id():
    model = Bigram().eval()
    model.table = torch.zeros(3, 10)
    score = likelihood_scorer(model, Digits(), prompt="0", max_length=5, batch_size=2)

    values = score("9", ["00", "1"])["score"]
    torch.testing.assert_close(values, -torch.full_like(values, 10).log())


def test_report_unknown_input_vocabulary_errors_with_their_original_cause():
    model = Bigram().eval()
    model.table = torch.eye(3)
    score = likelihood_scorer(model, Digits(), prompt="0", max_length=6)

    with pytest.raises(ValueError, match="vocabulary") as error:
        score("91", ["1"])
    assert isinstance(error.value.__cause__, IndexError)
