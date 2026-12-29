"""Shared validation for JSON input."""


def unique_fields(items: list[tuple[str, object]]) -> dict[str, object]:
    """Reject ambiguous JSON objects before a repeated key can hide a gain or ID."""
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate field in JSON object")
    return result
