"""A portable, tamper-evident record of one answer and the evidence behind it.

``build_answer_bundle`` packs the question, the answer, the cited evidence, the evidence level, the open
contradictions and the grounding result into one JSON-serialisable dict with a SHA-256 ``digest``. A reviewer
can store it, hand it on, and later call ``verify_answer_bundle`` to learn whether anything was changed.

What the digest does and does not prove
---------------------------------------
It proves the bundle's content is unchanged since it was built (any edit to any field changes the digest). It
does not prove who built it (there is no signature) and it does not prove the answer is correct. Nothing here
calls a model or the database: the bundle is assembled only from fields the retrieval already returned for
this caller, so it carries nothing the caller could not already see.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

BUNDLE_VERSION = "answer-bundle/1"
DIGEST_ALGORITHM = "sha256"
_EXCERPT = 300


def _canonical(value: Any) -> bytes:
    """Stable bytes for hashing: sorted keys, no whitespace, UTF-8, no ASCII escaping."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str).encode("utf-8")


def _digest(body: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical(body)).hexdigest()


def _evidence_view(item: dict[str, Any]) -> dict[str, Any]:
    trust = item.get("trust") or {}
    return {
        "id": item.get("id"),
        "source": item.get("source"),
        "document_id": item.get("document_id"),
        "cited": bool(item.get("cited")),
        "current": item.get("current"),
        "authority_level": trust.get("authority_level"),
        "excerpt": (item.get("excerpt") or "")[:_EXCERPT],
    }


def build_answer_bundle(
    *,
    question: str,
    answer: str,
    explanation: dict[str, Any] | None,
    evidence_bundle: dict[str, Any] | None = None,
    citations: list[str] | None = None,
    tenant: str = "",
    valid_at: str | None = None,
    transaction_at: str | None = None,
) -> dict[str, Any]:
    """Assemble the bundle and seal it with its digest."""
    explanation = explanation or {}
    grounding = explanation.get("grounding") or {}
    body: dict[str, Any] = {
        "version": BUNDLE_VERSION,
        "tenant": tenant,
        "question": question,
        "answer": answer,
        "citations": list(citations or explanation.get("citations") or []),
        "valid_at": valid_at,
        "transaction_at": transaction_at,
        "schema_version": explanation.get("schema_version"),
        "evidence_level": explanation.get("evidence_level"),
        "contradictions": explanation.get("contradictions") or [],
        "grounding": {
            "statements": grounding.get("statements"),
            "grounded": grounding.get("grounded"),
            "unsupported_statements": grounding.get("unsupported_statements") or [],
        },
        "evidence": [_evidence_view(i) for i in explanation.get("evidence") or []],
        "evidence_bundle": evidence_bundle or {},
        "limitations": [lim.get("code") for lim in explanation.get("limitations") or [] if lim.get("code")],
    }
    return {**body, "digest_algorithm": DIGEST_ALGORITHM, "digest": _digest(body)}


def bundle_from_result(result: Any, *, tenant: str = "") -> dict[str, Any]:
    """Build the bundle straight from a ``QueryResult`` (or any object with the same attributes)."""
    return build_answer_bundle(
        question=result.question, answer=result.answer, explanation=getattr(result, "explanation", None),
        evidence_bundle=getattr(result, "evidence_bundle", None), citations=list(getattr(result, "citations", []) or []),
        tenant=tenant, valid_at=getattr(result, "valid_at", None), transaction_at=getattr(result, "transaction_at", None),
    )


def verify_answer_bundle(bundle: dict[str, Any]) -> bool:
    """True when the bundle's content still hashes to its recorded digest."""
    if bundle.get("digest_algorithm") != DIGEST_ALGORITHM or not isinstance(bundle.get("digest"), str):
        return False
    body = {k: v for k, v in bundle.items() if k not in ("digest", "digest_algorithm")}
    return _digest(body) == bundle["digest"]


def write_answer_bundle(bundle: dict[str, Any], path: str | Path) -> Path:
    target = Path(path)
    target.write_text(json.dumps(bundle, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    return target


def read_answer_bundle(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ── Reports over a set of bundles (offline, no model, no database) ───────────

_EXT = re.compile(r"\.(txt|pdf|md|docx?|html?)$", re.I)


def _document_key(value: Any) -> str:
    return _EXT.sub("", str(value or "").strip()).casefold()


def summarize_bundles(bundles: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate answer quality over stored bundles, including the unsupported-statement rate.

    ``unsupported_statement_rate`` is the share of checkable answer statements whose content words are not
    mostly present in the retrieved evidence (the lexical ``grounding_check``). It is a screening number, not
    a faithfulness score: a statement can reuse the evidence's words and still misstate it.
    """
    statements = sum(int((b.get("grounding") or {}).get("statements") or 0) for b in bundles)
    unsupported = sum(len((b.get("grounding") or {}).get("unsupported_statements") or []) for b in bundles)
    levels = Counter(((b.get("evidence_level") or {}).get("level") or "unknown") for b in bundles)
    contradiction_status = Counter(
        c.get("status") for b in bundles for c in (b.get("contradictions") or []) if c.get("status"))
    return {
        "answers": len(bundles),
        "intact": sum(1 for b in bundles if verify_answer_bundle(b)),
        "statements": statements,
        "unsupported_statements": unsupported,
        "unsupported_statement_rate": round(unsupported / statements, 4) if statements else None,
        "answers_with_unsupported_statements": sum(
            1 for b in bundles if (b.get("grounding") or {}).get("unsupported_statements")),
        "evidence_levels": dict(sorted(levels.items())),
        "answers_with_contradictions": sum(1 for b in bundles if b.get("contradictions")),
        "contradiction_status": dict(sorted(contradiction_status.items())),
    }


def answers_affected_by(bundles: list[dict[str, Any]], document_ids: list[str]) -> list[dict[str, Any]]:
    """Which stored answers relied on documents that are being superseded, withdrawn or amended?

    A read-only "what changes if...?" over past answers: nothing is written, so no transaction or rollback is
    needed. ``loses_all_support`` marks answers whose every cited document is among the changed ones.
    """
    changed = {_document_key(d) for d in document_ids if d}
    affected: list[dict[str, Any]] = []
    for bundle in bundles:
        cited = {_document_key(e.get("document_id") or e.get("source"))
                 for e in bundle.get("evidence") or [] if e.get("cited")}
        cited |= {_document_key(c) for c in bundle.get("citations") or []}
        cited.discard("")
        hit = sorted(cited & changed)
        if hit:
            affected.append({
                "question": bundle.get("question"),
                "digest": bundle.get("digest"),
                "changed_documents_cited": hit,
                "other_documents_cited": sorted(cited - changed),
                "loses_all_support": cited <= changed,
                "evidence_level": (bundle.get("evidence_level") or {}).get("level"),
            })
    return affected


__all__ = [
    "BUNDLE_VERSION", "answers_affected_by", "build_answer_bundle", "bundle_from_result", "read_answer_bundle",
    "summarize_bundles", "verify_answer_bundle", "write_answer_bundle",
]
