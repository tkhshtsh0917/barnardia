"""Compare saved reader answers against ranked sources and annotated proofs."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import fmean

from barnardia.bench.artifacts import read_artifact
from barnardia.bench.comparison_metrics import measure
from barnardia.bench.external_schema import description, identifier, validate_seconds
from barnardia.bench.report_output import write_json_stdout
from barnardia.evidence.audit import audit_citations
from barnardia.train.features.panels import load_panel, unique_fields


def digest(value: object) -> str:
    """Hash a canonical JSON value, preserving string versus integer IDs."""
    raw = json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return sha256(raw.encode()).hexdigest()


def fields(value: dict, names: str, *, optional: str = "") -> None:
    if not isinstance(value, dict) or value.keys() - set(optional.split()) != set(names.split()):
        raise ValueError(f"expected fields {names}")


def array(value: list, *, empty: bool = False) -> list:
    if not isinstance(value, list) or (not empty and not value):
        raise ValueError("expected an array of the required length")
    return value


def number(value: int, lower: int, upper: int) -> int:
    if type(value) is not int or not lower <= value <= upper:
        raise ValueError(f"expected an integer in [{lower}, {upper}]")
    return value


def span(source: dict, sources: dict) -> tuple[str, str]:
    """Resolve a half-open Unicode range in one specific panel document."""
    fields(source, "id start end")
    key = digest(identifier(source["id"]))
    text = sources[key]
    start = number(source["start"], 0, len(text) - 1)
    end = number(source["end"], start + 1, len(text))
    description(text[start:end])
    return key, text[start:end]


def requirements(row: dict, question: dict, excerpts: list) -> tuple[dict, dict]:
    """Each required claim accepts any one of its complete proof sets."""
    fields(row, "id requirements")
    if identifier(row["id"]) != identifier(question["id"]):
        raise ValueError("question IDs must match in order")
    description(question["query"])
    sources = {}
    for doc in question["candidates"]:
        if not isinstance(doc.get("text"), str) or not doc["text"].strip():
            raise ValueError("every candidate needs nonblank text, even when not displayed")
        description(doc["text"])
        sources[digest(identifier(doc["id"]))] = doc["text"]

    bounds = {digest(e["id"]): e for e in array(excerpts, empty=True)}
    needs = {}
    for item in array(row["requirements"], empty=True):
        fields(item, "name alternatives")
        name = item["name"]
        description(name)
        if name in needs:
            raise ValueError("duplicate requirement")

        needs[name] = []
        for group in array(item["alternatives"], empty=True):
            proof = {}
            shown = True
            for quote in array(group):
                key, text = span(quote, sources)
                proof.setdefault(key, []).append(text)
                display = bounds.get(key)
                if not display or display["start"] > quote["start"] or display["end"] < quote["end"]:
                    shown = False

            if shown:
                needs[name].append(proof)
    return sources, needs


def context_for(row: dict, sources: dict, ranking: list[str], question: str, settings: dict) -> dict:
    """Rebuild the numbered display in presentation order, including any clipping."""
    context = {}
    for excerpt in array(row["excerpts"], empty=True):
        key, text = span(excerpt, sources)
        if key not in ranking or key in context:
            raise ValueError("expected distinct ranked sources")
        context[key] = text

    prompt = [settings["instruction"], question]
    prompt.extend(f"[{i}] {text}" for i, text in enumerate(context.values(), 1))
    if row["prompt_sha256"] != sha256("\n".join(prompt).encode()).hexdigest():
        raise ValueError("displayed prompt mismatch")
    # A request can fail the budget check before any tokens are sent.
    unsent = row["status"] == "failed" and not context
    number(row["tokens"], 0 if unsent else 1, settings["budget"])
    validate_seconds(row["seconds"])
    return context


def check_claims(needs: dict, context: dict, claims: dict) -> tuple[bool, bool]:
    """Require both an affirmative judgment and a complete cited proof for every claim."""
    if not needs or not isinstance(claims, dict) or claims.keys() != needs.keys():
        raise ValueError("expected one judgment per required claim")

    correct = supported = True
    for name, alternatives in needs.items():
        vote = claims[name]
        fields(vote, "correct supported citations")
        if type(vote["correct"]) is not bool or type(vote["supported"]) is not bool:
            raise ValueError("expected boolean judgments")
        refs = array(vote["citations"], empty=True)
        if any(type(i) is not int for i in refs):
            raise ValueError("expected integer citations")

        numbers = dict(enumerate(context, 1))
        cited = [numbers.get(i, "") for i in refs]
        audit = audit_citations(alternatives, context, cited)
        correct &= vote["correct"]
        supported &= vote["supported"] and audit.sufficient_citations

    return correct, supported


def validate_response(row: dict, answerable: bool) -> None:
    """Keep extra assertions separate from the question's required claims."""
    status = row["status"]
    if status not in ("answered", "abstained", "failed", "unjudged"):
        raise ValueError("unknown reader status")
    if status != "answered" and row["claims"] is not None:
        raise ValueError("unexpected claim votes")
    if status == "failed":
        if row["answer"] is not None:
            raise ValueError("unexpected answer for a failure")
    else:
        if not isinstance(row["answer"], str) or not row["answer"].strip():
            raise ValueError("expected a nonblank answer or a failed row with a null answer")
        description(row["answer"])

    if "unsupported_extra_claims" in row:
        if status != "answered" or not answerable or type(row["unsupported_extra_claims"]) is not bool:
            raise ValueError("unsupported_extra_claims requires a boolean on an answered, answerable row")


def observe(row: dict, needs: dict, context: dict, complete: bool) -> Counter:
    """Keep failed, abstained and unjudged rows in the answerable denominator."""
    possible = bool(needs)
    enough = possible and all(audit_citations(p, context, []).sufficient_context for p in needs.values())
    counts = Counter(answerable=int(possible), covered=int(enough), incomplete=int(not complete))
    validate_response(row, possible)
    status = row["status"]
    counts[status] += 1
    if status == "abstained":
        counts["correct_abstentions"] += int(not possible)
    if status == "answered" and not possible:
        if row["claims"] is not None:
            raise ValueError("no claims expected on an unanswerable question")
        counts["unsupported_answers"] += 1
    elif status == "answered":
        correct, supported = check_claims(needs, context, row["claims"])
        supported = supported and not row.get("unsupported_extra_claims", False)
        counts.update(
            correct=int(correct),
            citation_failures=int(not supported),
            grounded=int(correct and supported and complete),
        )
    return counts


def summarize(counts: Counter, size: int, scores: list[float]) -> dict:
    names = """answerable covered incomplete failed unjudged abstained answered correct
               grounded citation_failures unsupported_answers correct_abstentions"""
    return dict(
        queries=size,
        **{name: counts[name] for name in names.split()},
        grounded_rate=counts["grounded"] / counts["answerable"] if counts["answerable"] else None,
        ndcg=fmean(scores) if scores else None,
        ndcg_queries=len(scores),
    )


def evaluate(root: Path, run: dict, panel: list, spec: dict, cutoff: int) -> dict:
    """Verify a run against the original ranking and count only observed successes."""
    fields(run, "name report report_sha256 method rows")
    description(run["name"])
    description(run["report"])
    if run["method"] is not None and not isinstance(run["method"], str):
        raise ValueError("expected a string score field or null")
    artifact = read_artifact(root / run["report"], panel, spec["panel_sha256"], cutoff, run["method"])
    if artifact.metadata["report_sha256"] != run["report_sha256"]:
        raise ValueError("ranking fingerprint mismatch")

    missing = []
    counts = Counter()
    scores = []
    rows = zip(panel, spec["labels"], artifact.rankings, array(run["rows"]), strict=True)
    for question, label, ranking, row in rows:
        fields(
            row,
            "id excerpts prompt_sha256 tokens seconds status answer claims record_sha256",
            optional="unsupported_extra_claims",
        )
        if identifier(row["id"]) != question["id"]:
            raise ValueError("reader row ID mismatch")
        if row["record_sha256"] != fingerprint(spec, run, label, row):
            raise ValueError("reader record mismatch")

        sources, needs = requirements(label, question, row["excerpts"])
        docs = question["candidates"]
        ranked = [digest(docs[i]["id"]) for i in ranking.positions[:cutoff]]
        context = context_for(row, sources, ranked, question["query"], spec["settings"])
        # Use zero-based indices to keep IDs, annotations and answers private.
        missing.append([i for i, proofs in enumerate(needs.values()) if not proofs])
        counts.update(observe(row, needs, context, ranking.complete))
        score = measure([d["gain"] for d in docs], ranking, cutoff)["ndcg"]
        if score is not None:
            scores.append(score)

    return dict(name=run["name"], missing_requirements=missing, **summarize(counts, len(panel), scores))


def fingerprint(spec: dict, run: dict, label: dict, row: dict) -> str:
    """Bind review records to their settings, method, source files and judgments."""
    header = {k: run[k] for k in ("name", "report_sha256", "method")}
    record = {k: v for k, v in row.items() if k != "record_sha256"}
    return digest([spec["panel_sha256"], spec["settings"], header, label, record])


def compare(panel_path: Path, manifest: Path) -> dict:
    panel, actual = load_panel(panel_path)
    spec = json.loads(manifest.read_bytes(), object_pairs_hook=unique_fields)
    fields(spec, "panel_sha256 settings labels runs")
    if spec["panel_sha256"] != actual:
        raise ValueError("panel fingerprint mismatch")
    settings = spec["settings"]
    fields(settings, "reader revision generation instruction timing_scope budget cutoff")
    for key in ("reader", "revision", "generation", "instruction", "timing_scope"):
        description(settings[key])
    number(settings["budget"], 1, 2**31 - 1)
    cutoff = number(settings["cutoff"], 1, 2**31 - 1)
    array(spec["labels"])

    runs = [evaluate(manifest.parent, run, panel, spec, cutoff) for run in array(spec["runs"])]
    if len({r["name"] for r in runs}) != len(runs):
        raise ValueError("duplicate run name")
    return dict(panel_sha256=actual, cutoff=cutoff, runs=runs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()

    try:
        payload = json.dumps(compare(args.panel, args.manifest), allow_nan=False, indent=2)
        write_json_stdout(payload, hint="use UTF-8 stdout")
    except (KeyError, IndexError, TypeError, AttributeError, RecursionError):
        parser.error("invalid evidence input or unknown source")
    except (ValueError, OverflowError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
