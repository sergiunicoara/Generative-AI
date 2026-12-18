"""Evidence level and visible contradictions for an answer (deterministic, no LLM).

Two small, separate questions the answer explanation did not answer in one word:

* **How well is this answer supported?**  ``assess_evidence_level`` counts the *independent* documents behind
  the cited evidence and weighs their authority, instead of trusting a model's own confidence.
* **Do the sources disagree, and who wins?**  ``describe_contradictions`` turns the open ``Conflict`` records
  into entries that name both sides and say whether the authority hierarchy settles it. A conflict is never
  hidden: when the hierarchy decides, the entry says so and why; when it cannot, both sides stay shown.

Authority levels follow ``graphrag.graph.trust.AUTHORITY_FACTOR``: 1 is the most authoritative, 4 the least.
A document with no recorded level is treated as level 3 (ordinary), because most corpora do not tag it and
treating "unknown" as the weakest level would make "confirmed" unreachable.

Status: this labels how much evidence backs the answer. It does not check that the answer's *wording* follows
the evidence (that is ``explanation.grounding_check``) and it is not a calibrated probability.
"""
from __future__ import annotations

import re
from typing import Any

from graphrag.retrieval.conflict_relevance import conflict_document_keys

DEFAULT_AUTHORITY_LEVEL = 3
# At or below this level a single document is enough: an official or normative source.
NORMATIVE_LEVEL = 2
# A second document only adds confidence if at least one of them is not the weakest tier.
MIN_CORROBORATING_LEVEL = 3

OBSERVATION, POSSIBLE, CONFIRMED, UNSUPPORTED = "observation", "possible", "confirmed", "unsupported"

_EXT = re.compile(r"\.(txt|pdf|md|docx?|html?)$", re.I)


def _key(value: Any) -> str:
    return _EXT.sub("", str(value or "").strip()).casefold()


def _authority(item: dict) -> int:
    trust = item.get("trust") or {}
    level = trust.get("authority_level")
    try:
        return int(level) if level is not None else DEFAULT_AUTHORITY_LEVEL
    except (TypeError, ValueError):
        return DEFAULT_AUTHORITY_LEVEL


def _document_of(item: dict) -> str:
    return _key(item.get("document_id") or item.get("source"))


def _usable(item: dict) -> bool:
    """Evidence that can support a claim: current, and not rejected by a reviewer."""
    trust = item.get("trust") or {}
    return item.get("current") is not False and trust.get("verification_status") != "REJECTED"


def assess_evidence_level(evidence_items: list[dict], *, contested: bool = False) -> dict[str, Any]:
    """Label the support behind an answer as unsupported / observation / possible / confirmed.

    * ``confirmed``   -- an official source (level <= 2), or two independent documents of ordinary or better
      authority. Never reached while the answer is ``contested``.
    * ``possible``    -- two or more independent documents, all of the weakest tier; or a ``confirmed`` result
      held back because open conflicts touch the answer.
    * ``observation`` -- a single ordinary or informal document.
    * ``unsupported`` -- no usable cited evidence at all.
    """
    cited = [i for i in evidence_items if i.get("cited")] or list(evidence_items)
    usable = [i for i in cited if _usable(i)]
    best_by_document: dict[str, int] = {}
    for item in usable:
        document = _document_of(item)
        if not document:
            continue
        best_by_document[document] = min(best_by_document.get(document, 99), _authority(item))
    documents = len(best_by_document)
    best = min(best_by_document.values()) if best_by_document else None

    if not usable or documents == 0:
        level, reason = UNSUPPORTED, "no current, cited evidence supports the answer"
    elif best is not None and best <= NORMATIVE_LEVEL:
        level, reason = CONFIRMED, f"backed by an official source (authority level {best})"
    elif documents >= 2 and best is not None and best <= MIN_CORROBORATING_LEVEL:
        level, reason = CONFIRMED, f"{documents} independent documents agree (best authority level {best})"
    elif documents >= 2:
        level, reason = POSSIBLE, f"{documents} independent documents, but all of the weakest authority tier"
    else:
        level, reason = OBSERVATION, "a single ordinary document supports the answer"

    if contested and level == CONFIRMED:
        level, reason = POSSIBLE, reason + "; held at 'possible' because open conflicts touch this answer"
    return {
        "level": level,
        "independent_documents": documents,
        "best_authority_level": best,
        "contested": bool(contested),
        "reason": reason,
    }


def describe_contradictions(conflicts: list[dict] | None, evidence_items: list[dict]) -> list[dict[str, Any]]:
    """One entry per open conflict: both sides, and whether the authority hierarchy settles it."""
    best_by_document: dict[str, int] = {}
    for item in evidence_items:
        document = _document_of(item)
        if document:
            best_by_document[document] = min(best_by_document.get(document, 99), _authority(item))
    names = {_document_of(i): (i.get("source") or i.get("document_id")) for i in evidence_items}

    entries: list[dict[str, Any]] = []
    for conflict in conflicts or []:
        retrieved = sorted(k for k in conflict_document_keys(conflict.get("sources")) if k in best_by_document)
        sides = [{"document": names.get(k) or k, "authority_level": best_by_document[k]} for k in retrieved]
        preferred, reason = None, ""
        if len(sides) < 2:
            status = "other_side_not_retrieved"
            reason = ("only one of the conflicting sources was retrieved for this answer"
                      if sides else "none of the conflicting sources was retrieved for this answer")
        else:
            levels = sorted({s["authority_level"] for s in sides})
            if len(levels) == 1:
                status = "unresolved_same_authority"
                reason = (f"the sources have the same authority level ({levels[0]}), so neither is "
                          "preferred; both are shown")
            else:
                status = "resolved_by_authority"
                winner = min(sides, key=lambda s: s["authority_level"])
                preferred = winner["document"]
                reason = (f"{winner['document']} (authority level {winner['authority_level']}) outranks "
                          f"the other source(s) (level {max(levels)})")
        entries.append({
            "conflict_id": conflict.get("conflict_id"),
            "entities": [e for e in (conflict.get("src"), conflict.get("tgt")) if e],
            "relation": conflict.get("relation"),
            "conflict_type": conflict.get("conflict_type"),
            "status": status,
            "sources": sides,
            "preferred": preferred,
            "reason": reason,
        })
    return entries


__all__ = [
    "CONFIRMED", "OBSERVATION", "POSSIBLE", "UNSUPPORTED",
    "assess_evidence_level", "describe_contradictions",
]
