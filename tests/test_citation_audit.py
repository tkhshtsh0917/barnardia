import pytest

from barnardia.evidence.audit import CitationAudit, audit_citations

PROOFS = [{"rule": ["5 days", "before"], "date": ["May"]}, {"faq": ["five days before"]}]
CONTEXT = {"rule": "5 days before", "date": "May", "faq": "five days before"}


def test_alternative_proofs_and_excess_citations():
    for refs in [["date", "rule"], ["faq"]]:
        assert audit_citations(PROOFS, CONTEXT, refs) == CitationAudit(True, True, True, True)

    assert audit_citations(PROOFS, CONTEXT, ["faq", "date"]) == CitationAudit(True, True, True, False)
    assert audit_citations(PROOFS, CONTEXT, ["rule"]) == CitationAudit(True, True, False, False)


def test_quotes_must_survive_pruning_in_the_right_document():
    excerpts = {"rule": "5 days", "date": "May before"}
    assert audit_citations(PROOFS, excerpts, list(excerpts)) == CitationAudit(False, True, False, False)
    assert audit_citations([], {}, []) == CitationAudit(False, True, False, False)


@pytest.mark.parametrize("refs", [["faq", "unknown"], ["faq", "faq"]])
def test_invalid_references_never_receive_credit(refs):
    assert audit_citations(PROOFS, CONTEXT, refs) == CitationAudit(True, False, False, False)


@pytest.mark.parametrize("proof", [{}, {"x": []}, {"x": "abc"}, {"x": [" "]}])
def test_empty_proofs_are_not_evidence(proof):
    with pytest.raises(ValueError, match="proof"):
        audit_citations([proof], {}, [])
