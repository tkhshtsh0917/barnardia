"""Synthetic fruit judgments and a loopback trace from the 0.21–0.24 wheels."""

PANEL = (
    b'{"id": "fruit", "split": "train", "query": "Which fruit is citrus?", "candidates": [{"id": 0, "text"'
    b': "apple", "gain": null}, {"id": 1, "text": "lemon", "gain": null}, {"id": 2, "text": "pear", "gain"'
    b": null}]}"
)
ANSWERS = [
    {
        "key": "fa82f5283e2c777b02fd12e85c8cc26d9024a3f431668bdf4ad98cbfea6edcaf",
        "query": "Which fruit is citrus?",
        "text": "apple",
        "criterion": "gain",
        "gain": 0,
    },
    {
        "key": "5f62099b271907f6619d2efd2196e87eab79197b5a44a2a8eff0b531b8c104ef",
        "query": "Which fruit is citrus?",
        "text": "lemon",
        "criterion": "gain",
        "gain": 1,
    },
    {
        "key": "7946b0eb61f60d59c58622e48ed6c754f96f06a3a42c06998f86f8fad89adf49",
        "query": "Which fruit is citrus?",
        "text": "pear",
        "criterion": "gain",
        "gain": 0,
    },
]
WINDOWS = [
    {
        "id": "fruit",
        "query": "Which fruit is citrus?",
        "candidates": [
            {"id": 0, "text": "apple", "gain": 0},
            {"id": 1, "text": "lemon", "gain": 1},
            {"id": 2, "text": "pear", "gain": 0},
        ],
        "split": "train",
        "gain_criterion": "gain",
    }
]
LEGACY = [
    {
        "panel_sha256": "e835f1e02f012fd6542ad79a1a82f408c144ad3967dcc8f0ffa2c57c73a2dc97",
        "rows": [{"id": "fruit", "seconds": 0, "result": {"ids": [0, 1, 2], "complete": True}}],
    },
    {
        "panel_sha256": "e835f1e02f012fd6542ad79a1a82f408c144ad3967dcc8f0ffa2c57c73a2dc97",
        "rows": [{"id": "fruit", "seconds": 0, "result": {"ids": [1, 0, 2], "complete": True}}],
    },
]
EXTERNAL = [
    {
        "kind": "external",
        "panel_sha256": "e835f1e02f012fd6542ad79a1a82f408c144ad3967dcc8f0ffa2c57c73a2dc97",
        "model": "input order",
        "revision": "1",
        "preprocessing": "plain text",
        "max_tokens": None,
        "timing_scope": None,
        "rows": [{"id": "fruit", "seconds": None, "result": {"ids": [0, 1, 2], "complete": True}}],
    },
    {
        "kind": "external",
        "panel_sha256": "e835f1e02f012fd6542ad79a1a82f408c144ad3967dcc8f0ffa2c57c73a2dc97",
        "model": "fruit",
        "revision": "1",
        "preprocessing": "plain text",
        "max_tokens": None,
        "timing_scope": None,
        "rows": [{"id": "fruit", "seconds": None, "ids": [0, 1, 2], "scores": {"score": [0.5, 0.9, 0.1]}}],
    },
]
TRACE = {
    "request": {
        "query": "original",
        "schedule": "top_window",
        "window_size": 2,
        "top_k": 2,
        "candidates": [{"id": "a", "text": "A"}, {"id": "b", "text": "B"}],
    },
    "calls": [
        {
            "window": {"id": 0, "candidates": [{"id": "a", "text": "A"}, {"id": "b", "text": "B"}]},
            "observation": {"Complete": ["b", "a"]},
            "usage": None,
            "sent": True,
            "attempts": [{"observation": {"Complete": ["b", "a"]}, "usage": None, "retry_wait_ms": None}],
            "preflight": None,
        }
    ],
    "result": {
        "ids": ["b", "a"],
        "provenance": ["FinalWindow", "FinalWindow"],
        "complete": True,
        "reason": None,
    },
}
ORIGINS = [
    (
        "0.21.0",
        "http://127.0.0.1:54385/v1",
        "59eaa84e2a1451353fe19872ed0ab3926e1059e4fc567f135b8cca429ee85e80",
        1,
    ),
    (
        "0.22.0",
        "http://127.0.0.1:54389/v1",
        "8dd8093052e149a689b8a1a7da5262c041a0a8f2c9e030293915559c0d57e749",
        0,
    ),
    (
        "0.23.0",
        "http://127.0.0.1:54391/v1",
        "fae95208ced5c74ccf081527cf4b4de2e6d4e649fbb65e722a83fe5762198676",
        0,
    ),
    (
        "0.24.0",
        "http://127.0.0.1:54393/v1",
        "1221f5593d29eeef9c171242fa9036de59a18f43460736df357bd6e6af3f4726",
        1,
    ),
]
