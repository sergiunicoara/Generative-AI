"""Near-duplicate business-definition detection (offline: lexical only, no model call, no database)."""
from __future__ import annotations

from datetime import datetime, timezone

from graphrag.context_graph.definition_dedup import definition_duplicate_warnings, find_near_duplicates
from graphrag.context_graph.definitions import BusinessDefinition, ExecutableForm
from graphrag.context_graph.knowledge import EvidenceRef, Predicate

NOW = datetime(2026, 8, 1, tzinfo=timezone.utc)


def _def(id_, term, definition, tenant="packaging_demo", version=1, **extra) -> BusinessDefinition:
    data = dict(id=id_, version=version, tenant=tenant, term=term, owner="user:owner", definition=definition,
               precision="exact",
               executable=ExecutableForm(kind="predicate",
                                         predicate=Predicate(fact="x", operator="gte", value=1)),
               sources=(EvidenceRef(source_id="SRC"),), status="published", recorded_at=NOW)
    data.update(extra)
    return BusinessDefinition.model_validate(data)


def test_different_terms_with_near_identical_bodies_are_flagged():
    """The case the roadmap item names: two departments, two terms, the same real concept."""
    a = _def("DEF-A", "active customer",
            "A customer with at least one order in the trailing twelve months.")
    b = _def("DEF-B", "current customer",
            "A customer with at least one order in the trailing 12 months.")
    candidates = find_near_duplicates([a, b])
    assert len(candidates) == 1
    candidate = candidates[0]
    assert {candidate.id_a, candidate.id_b} == {"DEF-A", "DEF-B"}
    assert candidate.body_score >= 85.0 and candidate.term_score < 85.0
    assert candidate.reason == "similar definition body, different term"


def test_genuinely_different_definitions_are_not_flagged():
    a = _def("DEF-A", "active customer", "A customer with an order in the trailing twelve months.")
    b = _def("DEF-B", "preferred vendor", "A supplier with a signed master services agreement.")
    assert find_near_duplicates([a, b]) == []


def test_a_near_identical_term_with_a_different_id_is_flagged_by_term():
    """A typo or small variant, not the exact-normalised collision the gate already handles."""
    a = _def("DEF-A", "minimum font size", "Smallest printed character height.")
    b = _def("DEF-B", "minimum fnot size", "A completely different notion entirely for this test.")
    candidates = find_near_duplicates([a, b])
    assert len(candidates) == 1 and candidates[0].reason == "similar term, different id"
    assert candidates[0].term_score >= 85.0


def test_an_exact_term_collision_is_left_to_the_stricter_duplicate_term_gate():
    """definitions.definition_issues already catches this case; this module is not a second copy of it."""
    a = _def("DEF-A", "Active Customer", "First wording of the definition, quite different from the other.")
    b = _def("DEF-B", "active customer", "Second wording, unrelated content so body similarity stays low.")
    assert find_near_duplicates([a, b]) == []


def test_two_tenants_defining_the_same_concept_are_never_compared():
    a = _def("DEF-A", "active customer", "A customer with a recent order.", tenant="aerospace")
    b = _def("DEF-A", "active customer", "A customer with a recent order.", tenant="automotive")
    assert find_near_duplicates([a, b]) == []


def test_an_older_version_of_the_same_definition_is_not_its_own_duplicate():
    v1 = _def("DEF-A", "active customer", "A customer with a recent order.", version=1)
    v2 = _def("DEF-A", "active customer", "A customer with a recent order, tightened wording.", version=2)
    assert find_near_duplicates([v1, v2]) == []


def test_thresholds_are_configurable():
    a = _def("DEF-A", "active customer", "Ordered in the last year.")
    b = _def("DEF-B", "current customer", "Ordered within the last year.")
    assert find_near_duplicates([a, b], body_threshold=99.0) == []
    assert find_near_duplicates([a, b], body_threshold=50.0) != []


def test_results_are_sorted_by_strongest_signal_first():
    a = _def("DEF-A", "active customer", "A customer with at least one order in the trailing year.")
    b = _def("DEF-B", "current customer", "A customer with at least one order in the trailing year.")
    c = _def("DEF-C", "preferred vendor", "Roughly similar wording but a notably different concept here.")
    candidates = find_near_duplicates([a, b, c], body_threshold=40.0)
    assert len(candidates) >= 1
    scores = [max(cand.term_score, cand.body_score) for cand in candidates]
    assert scores == sorted(scores, reverse=True)


def test_warnings_are_advisory_rows_in_the_same_shape_as_the_gates_duplicate_term_issue():
    a = _def("DEF-A", "active customer", "A customer with an order in the trailing twelve months.")
    b = _def("DEF-B", "current customer", "A customer with an order in the trailing 12 months.")
    rows = definition_duplicate_warnings([a, b])
    assert len(rows) == 1
    code, path, message = rows[0]
    assert code == "definition_possible_duplicate" and "DEF-A" in path and "DEF-B" in path
    assert "DEF-A" in message and "current customer" in message
