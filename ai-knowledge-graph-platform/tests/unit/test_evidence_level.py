"""Evidence level and visible contradictions: deterministic labels from the retrieved evidence."""

from __future__ import annotations

import json

from graphrag.retrieval.evidence_level import assess_evidence_level, describe_contradictions
from graphrag.retrieval.explanation import build_explanation


def item(doc, *, level=None, current=True, cited=True, verification="UNVERIFIED"):
    trust = {"verification_status": verification}
    if level is not None:
        trust["authority_level"] = level
    return {"id": f"c-{doc}", "source": doc, "document_id": doc, "cited": cited, "current": current,
            "trust": trust}


class TestEvidenceLevel:
    def test_no_usable_evidence_is_unsupported(self):
        assert assess_evidence_level([])["level"] == "unsupported"
        assert assess_evidence_level([item("a", current=False)])["level"] == "unsupported"
        assert assess_evidence_level([item("a", verification="REJECTED")])["level"] == "unsupported"

    def test_one_ordinary_document_is_an_observation(self):
        assert assess_evidence_level([item("a")])["level"] == "observation"
        assert assess_evidence_level([item("a", level=3)])["level"] == "observation"

    def test_one_informal_document_can_never_be_confirmed(self):
        out = assess_evidence_level([item("a", level=4), item("a", level=4)])
        # Two chunks of the SAME document are one independent source.
        assert out["independent_documents"] == 1
        assert out["level"] == "observation"

    def test_one_official_document_is_confirmed(self):
        out = assess_evidence_level([item("std", level=1)])
        assert out["level"] == "confirmed" and out["best_authority_level"] == 1

    def test_two_independent_ordinary_documents_are_confirmed(self):
        out = assess_evidence_level([item("a"), item("b")])
        assert out["level"] == "confirmed" and out["independent_documents"] == 2

    def test_two_informal_documents_are_only_possible(self):
        assert assess_evidence_level([item("a", level=4), item("b", level=4)])["level"] == "possible"

    def test_open_conflicts_cap_confirmed_at_possible(self):
        out = assess_evidence_level([item("std", level=1)], contested=True)
        assert out["level"] == "possible" and out["contested"] is True
        assert "open conflicts" in out["reason"]

    def test_non_current_documents_do_not_count_as_independent(self):
        out = assess_evidence_level([item("a"), item("b", current=False)])
        assert out["independent_documents"] == 1 and out["level"] == "observation"

    def test_only_cited_evidence_counts_when_any_is_cited(self):
        out = assess_evidence_level([item("a"), item("b", cited=False)])
        assert out["independent_documents"] == 1

    def test_uncited_evidence_is_used_when_nothing_is_cited(self):
        out = assess_evidence_level([item("a", cited=False), item("b", cited=False)])
        assert out["independent_documents"] == 2


class TestContradictions:
    def conflict(self, sources):
        return {"conflict_id": "k1", "src": "Landing Gear", "tgt": "600 h", "relation": "INSPECTED_EVERY",
                "conflict_type": "value_mismatch", "sources": sources}

    def test_higher_authority_source_is_named_as_preferred_with_a_reason(self):
        evidence = [item("AD-2024-03.pdf", level=1), item("SB-OLD.pdf", level=3)]
        [entry] = describe_contradictions([self.conflict("['AD-2024-03.pdf', 'SB-OLD.pdf']")], evidence)
        assert entry["status"] == "resolved_by_authority"
        assert entry["preferred"] == "AD-2024-03.pdf"
        assert "outranks" in entry["reason"]
        assert {s["document"] for s in entry["sources"]} == {"AD-2024-03.pdf", "SB-OLD.pdf"}

    def test_same_authority_sources_are_both_shown_and_none_is_preferred(self):
        evidence = [item("a.pdf", level=2), item("b.pdf", level=2)]
        [entry] = describe_contradictions([self.conflict("['a.pdf', 'b.pdf']")], evidence)
        assert entry["status"] == "unresolved_same_authority" and entry["preferred"] is None
        assert len(entry["sources"]) == 2

    def test_untagged_sources_count_as_the_same_authority(self):
        evidence = [item("a.pdf"), item("b.pdf")]
        [entry] = describe_contradictions([self.conflict("['a.pdf', 'b.pdf']")], evidence)
        assert entry["status"] == "unresolved_same_authority"

    def test_conflict_whose_other_side_was_not_retrieved_says_so(self):
        [entry] = describe_contradictions([self.conflict("['a.pdf', 'b.pdf']")], [item("a.pdf")])
        assert entry["status"] == "other_side_not_retrieved" and entry["preferred"] is None

    def test_no_conflicts_gives_an_empty_list(self):
        assert describe_contradictions(None, [item("a")]) == []
        assert describe_contradictions([], [item("a")]) == []


class TestExplanationWiring:
    BASE = dict(
        answer="The inspection interval for the main landing gear is 600 flight hours.",
        route=None,
        local_results={"chunks": [
            {"chunk_id": "c1", "source": "AD-2024-03.pdf", "document_id": "AD-2024-03.pdf",
             "text": "The inspection interval for the main landing gear is 600 flight hours.",
             "trust": {"current": True, "authority_level": 1, "factors": {}}},
            {"chunk_id": "c2", "source": "SB-OLD.pdf", "document_id": "SB-OLD.pdf",
             "text": "Older bulletin: interval 400 flight hours.",
             "trust": {"current": True, "authority_level": 3, "factors": {}}},
        ], "entity_edges": [], "entities": []},
        evidence=[], citations=["AD-2024-03.pdf", "SB-OLD.pdf"], sufficiency=None,
        schema_version="aero@1.0.0#abc", fallback={"triggered": False, "reason": None}, acl_enforced=False,
    )
    CONFLICTS = [{"conflict_id": "k1", "src": "Landing Gear", "tgt": "600 h", "relation": "INSPECTED_EVERY",
                  "conflict_type": "value_mismatch", "sources": "['AD-2024-03.pdf', 'SB-OLD.pdf']"}]

    def test_explanation_carries_level_and_contradictions(self):
        out = build_explanation(**self.BASE, conflicts=self.CONFLICTS)
        assert out["evidence_level"]["level"] == "possible"      # confirmed, held back by the conflict
        assert out["evidence_level"]["contested"] is True
        assert out["contradictions"][0]["status"] == "resolved_by_authority"
        assert "open_contradictions" in {lim["code"] for lim in out["limitations"]}
        json.dumps(out)

    def test_without_conflicts_the_answer_is_not_contested(self):
        out = build_explanation(**self.BASE)
        assert out["evidence_level"]["level"] == "confirmed"
        assert out["contradictions"] == []

    def test_access_control_withholds_conflict_details(self):
        out = build_explanation(**{**self.BASE, "acl_enforced": True}, conflicts=self.CONFLICTS)
        assert out["contradictions"] == []
        assert "contradictions_withheld" in {lim["code"] for lim in out["limitations"]}
        assert out["evidence_level"]["contested"] is True
