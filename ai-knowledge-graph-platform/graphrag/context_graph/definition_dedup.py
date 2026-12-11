"""Near-duplicate business definitions: two departments naming the same concept differently.

``definitions.definition_issues``' ``duplicate_definition_term`` gate catches the same *term* published
twice. It cannot catch the more common real failure: two departments independently define the same
underlying concept under different terms or wording ("active customer" in one domain, "current customer"
in another). This module flags that case for a human to look at -- it never merges or rejects anything.

Detection is lexical (`rapidfuzz`, the same library and default threshold the alias registry's fuzzy
tier already uses -- see ``graphrag/graph/alias_registry.py``), not semantic: ``BusinessDefinition`` has
no stored embedding, and computing one for every definition would call the embedding API on every pair
checked, which this module deliberately does not do. It will not catch two true synonyms that share no
wording ("active customer" vs. "current patron"); it will catch near-identical terms and definitions that
differ in spelling, phrasing or formatting, which is the overwhelming common case in practice. Comparing
by embedding similarity, if ever wanted, is a separate, cost-bearing decision -- not a silent upgrade of
this module.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import combinations

from graphrag.context_graph.definitions import BusinessDefinition

DEFAULT_TERM_SCORE_THRESHOLD = 85.0   # rapidfuzz ratio (0-100); same scale and default as
DEFAULT_BODY_SCORE_THRESHOLD = 85.0   # alias_registry's _DEFAULT_FUZZY_SCORE_THRESHOLD


def _normalize(text: str) -> str:
    return re.sub(r"[^0-9a-z]+", " ", text.casefold()).strip()


def _latest_per_id(definitions: list[BusinessDefinition]) -> list[BusinessDefinition]:
    """One definition per id (its highest version): an older version of the same definition is not a
    near-duplicate of its own later version, it is the same concept evolving."""
    latest: dict[str, BusinessDefinition] = {}
    for definition in definitions:
        current = latest.get(definition.id)
        if current is None or definition.version > current.version:
            latest[definition.id] = definition
    return sorted(latest.values(), key=lambda d: d.id)


@dataclass(frozen=True)
class DuplicateCandidate:
    """One pair of definitions that look like they describe the same concept."""
    id_a: str
    id_b: str
    term_a: str
    term_b: str
    term_score: float
    body_score: float
    reason: str  # "similar term, different id" | "similar definition body, different term" | both


def find_near_duplicates(
    definitions: list[BusinessDefinition], *,
    term_threshold: float = DEFAULT_TERM_SCORE_THRESHOLD,
    body_threshold: float = DEFAULT_BODY_SCORE_THRESHOLD,
) -> list[DuplicateCandidate]:
    """Candidate near-duplicate pairs, one tenant at a time; never compares across tenants.

    A pair whose terms normalise identically is skipped: that is an exact-term collision, already caught
    by ``definitions.definition_issues``'s ``duplicate_definition_term`` gate, and a stricter concern than
    this advisory check. Results are sorted by their strongest signal, most similar first."""
    candidates: list[DuplicateCandidate] = []
    by_tenant: dict[str, list[BusinessDefinition]] = {}
    for definition in definitions:
        by_tenant.setdefault(definition.tenant, []).append(definition)

    from rapidfuzz import fuzz  # already a project dependency (graphrag/graph/alias_registry.py)

    for items in by_tenant.values():
        for first, second in combinations(_latest_per_id(items), 2):
            term_a, term_b = _normalize(first.term), _normalize(second.term)
            if term_a == term_b:
                continue
            term_score = fuzz.ratio(term_a, term_b)
            body_score = fuzz.ratio(_normalize(first.definition), _normalize(second.definition))
            term_flag, body_flag = term_score >= term_threshold, body_score >= body_threshold
            if not (term_flag or body_flag):
                continue
            reason = ("similar term and definition body" if term_flag and body_flag
                     else "similar term, different id" if term_flag
                     else "similar definition body, different term")
            candidates.append(DuplicateCandidate(first.id, second.id, first.term, second.term,
                                                 term_score, body_score, reason))
    return sorted(candidates, key=lambda c: (-max(c.term_score, c.body_score), c.id_a, c.id_b))


def definition_duplicate_warnings(definitions: list[BusinessDefinition]) -> list[tuple[str, str, str]]:
    """``(code, path, message)`` rows in the same shape as ``definitions.definition_issues``, for a review
    queue or report to display alongside the hard gate's findings. These are advisory: nothing here fails
    ``check_pack_issues`` or blocks a publish, because lexical similarity does not prove two definitions
    are actually the same concept -- a human reviewer decides that, same as for any other conflict this
    platform surfaces rather than resolves on its own."""
    return [("definition_possible_duplicate", f"definitions/{c.id_a}+{c.id_b}",
            f"{c.id_a} ({c.term_a!r}) and {c.id_b} ({c.term_b!r}) look like the same concept "
            f"({c.reason}, term {c.term_score:.0f}/body {c.body_score:.0f}): consider reconciling them")
           for c in find_near_duplicates(definitions)]


__all__ = ["DuplicateCandidate", "definition_duplicate_warnings", "find_near_duplicates"]
