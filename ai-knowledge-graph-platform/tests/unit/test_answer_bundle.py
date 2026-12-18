"""Answer bundle: deterministic, self-describing, and tamper-evident."""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest

from graphrag.retrieval.answer_bundle import (
    build_answer_bundle, bundle_from_result, read_answer_bundle, verify_answer_bundle, write_answer_bundle,
)
from tests.unit.test_evidence_level import TestExplanationWiring
from graphrag.retrieval.explanation import build_explanation


@pytest.fixture
def explanation():
    return build_explanation(**TestExplanationWiring.BASE, conflicts=TestExplanationWiring.CONFLICTS)


@pytest.fixture
def bundle(explanation):
    return build_answer_bundle(
        question="What is the inspection interval?", answer=explanation["answer"], explanation=explanation,
        evidence_bundle={"chunk_ids": ["c1", "c2"], "source_count": 2}, tenant="aerospace",
        valid_at="2026-12-01", transaction_at="2026-12-18T00:00:00Z")


def test_bundle_carries_the_audit_fields(bundle):
    for key in ("question", "answer", "citations", "evidence_level", "contradictions", "grounding", "evidence",
                "evidence_bundle", "limitations", "tenant", "valid_at", "transaction_at", "digest"):
        assert key in bundle
    assert bundle["evidence_level"]["level"] == "possible"
    assert bundle["contradictions"][0]["status"] == "resolved_by_authority"
    assert bundle["tenant"] == "aerospace" and len(bundle["digest"]) == 64
    json.dumps(bundle)


def test_digest_is_deterministic(explanation):
    args = dict(question="q", answer="a", explanation=explanation, tenant="t")
    assert build_answer_bundle(**args)["digest"] == build_answer_bundle(**args)["digest"]


def test_fresh_bundle_verifies(bundle):
    assert verify_answer_bundle(bundle) is True


@pytest.mark.parametrize("path, value", [
    (("answer",), "The interval is 400 flight hours."),
    (("question",), "something else"),
    (("tenant",), "other"),
    (("evidence_level", "level"), "confirmed"),
    (("contradictions",), []),
])
def test_any_edit_breaks_verification(bundle, path, value):
    tampered = copy.deepcopy(bundle)
    target = tampered
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    assert verify_answer_bundle(tampered) is False


def test_editing_the_digest_or_algorithm_fails(bundle):
    assert verify_answer_bundle({**bundle, "digest": "0" * 64}) is False
    assert verify_answer_bundle({**bundle, "digest_algorithm": "md5"}) is False
    assert verify_answer_bundle({k: v for k, v in bundle.items() if k != "digest"}) is False


def test_bundle_survives_a_file_round_trip(bundle, tmp_path):
    path = write_answer_bundle(bundle, tmp_path / "b.json")
    assert verify_answer_bundle(read_answer_bundle(path)) is True


def test_excerpts_are_capped_and_no_full_chunk_text_is_copied(explanation):
    explanation["evidence"][0]["excerpt"] = "x" * 1000
    bundle = build_answer_bundle(question="q", answer="a", explanation=explanation)
    assert len(bundle["evidence"][0]["excerpt"]) == 300


def test_missing_explanation_still_yields_a_valid_bundle():
    bundle = build_answer_bundle(question="q", answer="a", explanation=None)
    assert verify_answer_bundle(bundle) and bundle["evidence"] == [] and bundle["evidence_level"] is None


def test_bundle_from_result(explanation):
    result = SimpleNamespace(question="q", answer=explanation["answer"], explanation=explanation,
                             evidence_bundle={"chunk_ids": ["c1"]}, citations=["AD-2024-03.pdf"],
                             valid_at=None, transaction_at=None)
    bundle = bundle_from_result(result, tenant="aerospace")
    assert bundle["citations"] == ["AD-2024-03.pdf"] and verify_answer_bundle(bundle)


def test_cli_exports_then_verifies_and_detects_tampering(explanation, tmp_path):
    from scripts.export_answer_bundle import main

    result_file = tmp_path / "result.json"
    result_file.write_text(json.dumps({"question": "q", "answer": explanation["answer"],
                                       "explanation": explanation, "citations": ["x"]}), encoding="utf-8")
    out = tmp_path / "bundle.json"
    assert main(["--result", str(result_file), "--out", str(out), "--tenant", "acme"]) == 0
    assert main(["--verify", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    data["answer"] = "changed"
    out.write_text(json.dumps(data), encoding="utf-8")
    assert main(["--verify", str(out)]) == 1


# ── reports over many bundles ─────────────────────────────────────────────────

def _bundle(question, cited_docs, *, unsupported=0, statements=4, level="confirmed", contradictions=()):
    explanation = {
        "answer": "a", "citations": list(cited_docs), "schema_version": "s",
        "evidence_level": {"level": level}, "contradictions": list(contradictions),
        "grounding": {"statements": statements, "grounded": statements - unsupported,
                      "unsupported_statements": ["x"] * unsupported},
        "evidence": [{"id": f"c-{d}", "source": d, "document_id": d, "cited": True, "current": True,
                      "trust": {}, "excerpt": "t"} for d in cited_docs],
        "limitations": [],
    }
    return build_answer_bundle(question=question, answer="a", explanation=explanation, citations=list(cited_docs))


class TestSummary:
    def test_unsupported_statement_rate_and_level_counts(self):
        from graphrag.retrieval.answer_bundle import summarize_bundles
        out = summarize_bundles([
            _bundle("q1", ["a.pdf"], unsupported=1, statements=4),
            _bundle("q2", ["b.pdf"], unsupported=0, statements=6, level="observation"),
            _bundle("q3", ["c.pdf"], statements=0, level="possible",
                    contradictions=[{"status": "unresolved_same_authority"}]),
        ])
        assert out["answers"] == 3 and out["intact"] == 3
        assert out["statements"] == 10 and out["unsupported_statements"] == 1
        assert out["unsupported_statement_rate"] == 0.1
        assert out["answers_with_unsupported_statements"] == 1
        assert out["evidence_levels"] == {"confirmed": 1, "observation": 1, "possible": 1}
        assert out["contradiction_status"] == {"unresolved_same_authority": 1}

    def test_rate_is_none_when_nothing_is_checkable(self):
        from graphrag.retrieval.answer_bundle import summarize_bundles
        assert summarize_bundles([_bundle("q", ["a.pdf"], statements=0)])["unsupported_statement_rate"] is None
        assert summarize_bundles([])["unsupported_statement_rate"] is None

    def test_tampered_bundle_is_not_counted_as_intact(self):
        from graphrag.retrieval.answer_bundle import summarize_bundles
        good, bad = _bundle("q1", ["a.pdf"]), _bundle("q2", ["b.pdf"])
        bad["answer"] = "edited"
        assert summarize_bundles([good, bad])["intact"] == 1


class TestAffectedAnswers:
    def test_finds_answers_that_cited_a_changed_document(self):
        from graphrag.retrieval.answer_bundle import answers_affected_by
        out = answers_affected_by([
            _bundle("only old", ["AD-2022-01.pdf"]),
            _bundle("old and new", ["AD-2022-01.pdf", "AD-2024-03.pdf"]),
            _bundle("unrelated", ["SB-9.pdf"]),
        ], ["ad-2022-01"])
        assert [a["question"] for a in out] == ["only old", "old and new"]
        assert out[0]["loses_all_support"] is True
        assert out[1]["loses_all_support"] is False and out[1]["other_documents_cited"] == ["ad-2024-03"]

    def test_nothing_changed_nothing_affected(self):
        from graphrag.retrieval.answer_bundle import answers_affected_by
        assert answers_affected_by([_bundle("q", ["a.pdf"])], []) == []
        assert answers_affected_by([_bundle("q", ["a.pdf"])], ["zzz"]) == []


def test_report_cli_refuses_a_tampered_folder(tmp_path, capsys):
    from scripts.report_answer_bundles import main
    good = _bundle("q1", ["a.pdf"])
    (tmp_path / "good.json").write_text(json.dumps(good), encoding="utf-8")
    assert main([str(tmp_path), "--changed", "a.pdf"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["summary"]["answers"] == 1 and report["affected"][0]["loses_all_support"] is True
    bad = {**good, "answer": "edited"}
    (tmp_path / "bad.json").write_text(json.dumps(bad), encoding="utf-8")
    assert main([str(tmp_path)]) == 1
