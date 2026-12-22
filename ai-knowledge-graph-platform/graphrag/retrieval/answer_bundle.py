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
from collections import Counter
from pathlib import Path
from typing import Any

from graphrag.retrieval.evidence_level import document_aliases, document_key, group_documents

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
        "document_name": item.get("document_name"),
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
    # Reduce to plain JSON types first (datetimes, tuples), so what is hashed is exactly what gets written.
    body = json.loads(_canonical(body))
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
        c.get("status") for b in bundles for c in _affecting(b) if c.get("status"))
    return {
        "answers": len(bundles),
        "intact": sum(1 for b in bundles if verify_answer_bundle(b)),
        "statements": statements,
        "unsupported_statements": unsupported,
        "unsupported_statement_rate": round(unsupported / statements, 4) if statements else None,
        "answers_with_unsupported_statements": sum(
            1 for b in bundles if (b.get("grounding") or {}).get("unsupported_statements")),
        "evidence_levels": dict(sorted(levels.items())),
        "answers_with_contradictions": sum(1 for b in bundles if _affecting(b)),
        "contradiction_status": dict(sorted(contradiction_status.items())),
    }


def _affecting(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    return [c for c in bundle.get("contradictions") or [] if c.get("affects_answer", True)]


def _entity_keys(bundle: dict[str, Any]) -> set[str]:
    """Names that appear in citations because they are graph entities, not documents."""
    retrieved = bundle.get("evidence_bundle") or {}
    names = list(retrieved.get("entity_ids") or [])
    for edge in retrieved.get("graph_edges") or []:
        parts = str(edge).split("|")
        if len(parts) == 3:
            names += [parts[0], parts[2]]
    return {document_key(n) for n in names}


def answers_affected_by(bundles: list[dict[str, Any]], document_ids: list[str]) -> list[dict[str, Any]]:
    """Which stored answers relied on documents that are being superseded, withdrawn or amended?

    A read-only "what changes if...?" over past answers: nothing is written, so no transaction or rollback is
    needed. A document may be named by id or by filename. ``loses_all_support`` is True when every cited
    document is among the changed ones, False when an unchanged one remains, and None when it cannot be told
    (no passage matched a citation, or a citation names something that is neither a retrieved document nor a
    graph entity, such as a document cited through a community summary).
    """
    changed = {document_key(d) for d in document_ids if d}
    affected: list[dict[str, Any]] = []
    for bundle in bundles:
        evidence = bundle.get("evidence") or []
        cited = [e for e in evidence if e.get("cited")]
        citations = {document_key(c) for c in bundle.get("citations") or []} - {""}
        groups = group_documents(cited or evidence)
        hits = [(aliases, members) for aliases, members in groups if aliases & changed]
        hit_aliases = {a for aliases, _ in hits for a in aliases}
        cited_only = (citations & changed) - hit_aliases
        if not hits and not cited_only:
            continue

        others = [members for aliases, members in groups if not aliases & changed] if cited else []
        known = {a for e in evidence for a in document_aliases(e)} | {document_key(e.get("id")) for e in evidence}
        unexplained = citations - known - _entity_keys(bundle) - changed
        if others:
            loses = False
        elif cited and not unexplained:
            loses = True
        else:
            loses = None
        affected.append({
            "question": bundle.get("question"),
            "digest": bundle.get("digest"),
            "changed_documents_cited": sorted({_name(m) for _, m in hits} | cited_only),
            "other_documents_cited": sorted(_name(m) for m in others),
            "loses_all_support": loses,
            "evidence_level": (bundle.get("evidence_level") or {}).get("level"),
        })
    return affected


def _name(members: list[dict[str, Any]]) -> str:
    for field in ("document_name", "source", "document_id"):
        for item in members:
            if item.get(field) and item.get(field) != item.get("id"):
                return document_key(item[field])
    return ""


__all__ = [
    "BUNDLE_VERSION", "answers_affected_by", "build_answer_bundle", "bundle_from_result", "read_answer_bundle",
    "summarize_bundles", "verify_answer_bundle", "write_answer_bundle",
]
