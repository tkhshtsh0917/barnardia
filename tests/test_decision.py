"""Exercise binary decisions without a model dependency."""

import json

import pytest

from barnardia.decision import SystemOne

QUESTIONS = {"enough": ("Can we answer?", "Missing evidence", "Complete")}


def test_question_contract(monkeypatch):
    def post(self, body):
        request = json.loads(body)
        assert request["state"] == {"question": "いつ？"}
        assert request["questions"]["enough"] == {
            "type": "noul",
            "instructions": "Can we answer?",
            "criteria": {"false": "Missing evidence", "true": "Complete"},
        }
        return b'{"answers":{"enough":{"type":"noul","noul":0.9}}}'

    monkeypatch.setattr(SystemOne, "_post", post)
    client = SystemOne("http://localhost:8099/v1/systemone")

    assert client.predict({"question": "いつ？"}, QUESTIONS) == {"enough": 0.9}


@pytest.mark.parametrize("value", ["true", "NaN", "-1", "1.1", "null", '0,"noul":1'])
def test_invalid_probability(monkeypatch, value):
    data = '{"answers":{"enough":{"type":"noul","noul":' + value + "}}}"
    monkeypatch.setattr(SystemOne, "_post", lambda *_: data.encode())

    with pytest.raises(ValueError, match="probability|duplicate"):
        SystemOne("https://example.org").predict({}, QUESTIONS)


@pytest.mark.parametrize("data", [b"{}", b'{"answers":{"other":{}}}', b'{"answers":{"enough":[]}}'])
def test_invalid_answer_set(monkeypatch, data):
    monkeypatch.setattr(SystemOne, "_post", lambda *_: data)

    with pytest.raises(ValueError, match="decision"):
        SystemOne("https://example.org").predict({}, QUESTIONS)


@pytest.mark.parametrize("endpoint", ["file:///tmp", "http://name@host", "http://example.org:0"])
def test_invalid_endpoint(endpoint):
    with pytest.raises(ValueError, match="endpoint"):
        SystemOne(endpoint)
