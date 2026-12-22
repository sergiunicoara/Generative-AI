"""Evidence level and visible contradictions for an answer (deterministic, no LLM).

Two small, separate questions the answer explanation did not answer in one word:

* **How well is this answer supported?**  ``assess_evidence_level`` counts the *independent* documents behind
  the cited evidence and weighs their authority, instead of trusting a model's own confidence.
* **Do the sources disagree, and who wins?**  ``describe_contradictions`` turns the open ``Conflict`` records
  into entries that name both sides and say whether currency or the authority hierarchy settles it. A conflict
  is never hidden: when something decides, the entry says so and why; when nothing can, both sides stay shown.

Authority levels follow ``graphrag.graph.trust.AUTHORITY_FACTOR``: 1 is the most authoritative, 4 the least.
Ingestion stores an untagged document as level 4 (informal), so with untagged corpora an answer reaches at
most "possible"; "confirmed" needs a document that someone tagged level 3 or better. Evidence that carries no
level at all (not the normal ingestion path) is treated as level 3.

A document is known by several names (its id, its filename), and different parts of the platform use different
ones: conflicts record ids, citations record filenames. Every comparison here matches on all of them.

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
NOT_ASSESSED = "not_assessed"

_EXT = re.compile(r"\.(txt|pdf|md|docx?|html?)$", re.I)


def document_key(value: Any) -> str:
    """One document name, comparable: no file extension, case-folded."""
    return _EXT.sub("", str(value or "").strip()).casefold()


def document_aliases(item: dict) -> frozenset[str]:
    """Every name the passage's document goes by. A passage with no document has none.

    The chunk id is excluded: it is the fallback *label* of an unnamed passage, and counting it would turn
    two passages of one unknown document into two independent sources.
    """
    own = document_key(item.get("id"))
    names = {document_key(item.get(field)) for field in ("document_id", "document_name", "source")}
    return frozenset(n for n in names if n and n != own)


def group_documents(items: list[dict]) -> list[tuple[set[str], list[dict]]]:
    """Group passages that share any document name into ``(aliases, passages)``, one group per document."""
    groups: list[tuple[set[str], list[dict]]] = []
    for item in items:
        aliases = set(document_aliases(item))
        if not aliases:
            continue
        members = [item]
        separate = []
        for other_aliases, other_members in groups:
            if other_aliases & aliases:
                aliases |= other_aliases
                members = other_members + members
            else:
                separate.append((other_aliases, other_members))
        groups = separate + [(aliases, members)]
    return groups


def _authority(item: dict) -> int:
    level = (item.get("trust") or {}).get("authority_level")
    try:
        return int(level) if level is not None else DEFAULT_AUTHORITY_LEVEL
    except (TypeError, ValueError):
        return DEFAULT_AUTHORITY_LEVEL


def _usable(item: dict) -> bool:
    """Evidence that can support a claim: current, and not rejected by a reviewer."""
    trust = item.get("trust") or {}
    return item.get("current") is not False and trust.get("verification_status") != "REJECTED"


def not_assessed(reason: str, *, documents: int = 0, contested: bool | None = None) -> dict[str, Any]:
    """For answer paths that carry no passage evidence to judge: say so instead of guessing a level."""
    return {"level": NOT_ASSESSED, "independent_documents": documents, "best_authority_level": None,
            "contested": contested, "reason": reason}


def assess_evidence_level(evidence_items: list[dict], *, contested: bool = False) -> dict[str, Any]:
    """Label the support behind an answer as unsupported / observation / possible / confirmed.

    * ``confirmed``   -- an official source (level <= 2), or two independent documents of which one is level
      3 or better. Never reached while ``contested``, or when no passage could be matched to a citation.
    * ``possible``    -- two or more independent documents, all of the weakest tier; or a ``confirmed`` result
      held back for one of the two reasons above.
    * ``observation`` -- a single ordinary or informal document, or evidence that names no document.
    * ``unsupported`` -- no usable evidence at all.
    """
    cited = [i for i in evidence_items if i.get("cited")]
    usable = [i for i in (cited or evidence_items) if _usable(i)]
    groups = group_documents(usable)
    documents = len(groups)
    best = min((_authority(i) for _, members in groups for i in members), default=None)

    if not usable:
        level, reason = UNSUPPORTED, "no current, cited evidence supports the answer"
    elif best is None:
        level, reason = OBSERVATION, "the evidence cannot be attributed to a document"
    elif best <= NORMATIVE_LEVEL:
        level, reason = CONFIRMED, f"backed by an official source (authority level {best})"
    elif documents >= 2 and best <= MIN_CORROBORATING_LEVEL:
        level, reason = CONFIRMED, f"{documents} independent documents support it (best authority level {best})"
    elif documents >= 2:
        level, reason = POSSIBLE, f"{documents} independent documents, but all of the weakest authority tier"
    else:
        level, reason = OBSERVATION, "a single ordinary or informal document supports the answer"

    if level == CONFIRMED and not cited:
        level, reason = POSSIBLE, reason + "; held at 'possible' because no passage matched a citation"
    if level == CONFIRMED and contested:
        level, reason = POSSIBLE, reason + "; held at 'possible' because open conflicts affect this answer"
    return {
        "level": level,
        "independent_documents": documents,
        "best_authority_level": best,
        "contested": bool(contested),
        "reason": reason,
    }


def _display(members: list[dict]) -> str:
    for field in ("document_name", "source", "document_id"):
        for item in members:
            if item.get(field) and item.get(field) != item.get("id"):
                return str(item[field])
    return ""


def _settle(sides: list[dict]) -> tuple[str, str | None, str]:
    """``(status, preferred, reason)``. Currency comes first: an outdated source never wins on authority."""
    if len(sides) < 2:
        reason = ("only one of the conflicting sources was retrieved for this answer"
                  if sides else "none of the conflicting sources was retrieved for this answer")
        return "other_side_not_retrieved", None, reason
    current = [s for s in sides if s["current"]]
    if not current:
        return ("unresolved_none_current", None,
                "none of the conflicting sources is current, so none is preferred")
    if len(current) == 1:
        return ("resolved_by_currency", current[0]["document"],
                f"{current[0]['document']} is the only current source; the other(s) are superseded, "
                "expired or stale")
    best = min(s["authority_level"] for s in current)
    top = [s for s in current if s["authority_level"] == best]
    if len(top) > 1:
        return ("unresolved_same_authority", None,
                f"the current sources share the highest authority level ({best}), so neither is preferred; "
                "both are shown")
    return ("resolved_by_authority", top[0]["document"],
            f"{top[0]['document']} (authority level {best}) outranks the other current source(s)")


def describe_contradictions(conflicts: list[dict] | None, evidence_items: list[dict]) -> list[dict[str, Any]]:
    """One entry per open conflict, in order: both sides, and whether currency or authority settles it."""
    groups = group_documents(evidence_items)
    entries: list[dict[str, Any]] = []
    for conflict in conflicts or []:
        named = conflict_document_keys(conflict.get("sources"))
        sides = sorted(
            ({
                "document": _display(members),
                "authority_level": min(_authority(i) for i in members),
                "current": all(_usable(i) for i in members),
            } for aliases, members in groups if aliases & named),
            key=lambda side: side["document"],
        )
        status, preferred, reason = _settle(sides)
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
    "CONFIRMED", "NOT_ASSESSED", "OBSERVATION", "POSSIBLE", "UNSUPPORTED",
    "assess_evidence_level", "describe_contradictions", "document_aliases", "document_key",
    "group_documents", "not_assessed",
]
