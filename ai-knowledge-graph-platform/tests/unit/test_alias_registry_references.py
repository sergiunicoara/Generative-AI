"""Clause / section / article references resolve across Romanian and English, within one unit family."""
from __future__ import annotations

import pytest

from graphrag.graph.alias_registry import AliasRegistry, _normalize, _reference_key


def _registry(*canonical: tuple[str, str]) -> AliasRegistry:
    registry = AliasRegistry(None, tenant="t1")
    for name, type_ in canonical:
        registry._exact[_normalize(name)] = (name, type_)
    registry._rebuild_fuzzy_index()
    return registry


@pytest.mark.parametrize("text, expected", [
    ("clauza 8.5.1", "clause 8.5.1"),
    ("Clause 8.5.1", "clause 8.5.1"),
    ("clause 8 5 1", "clause 8.5.1"),          # the registry stores names with punctuation removed
    ("cl. 8.5.1", "clause 8.5.1"),
    ("sectiunea 4", "section 4"),
    ("Section 4", "section 4"),
    ("art. 5", "article 5"),
    ("articolul 5", "article 5"),
])
def test_reference_keys_map_both_languages_to_one_form(text, expected):
    assert _reference_key(text) == expected


@pytest.mark.parametrize("text", ["clause", "clause 8 and 9", "8.5.1", "clause eight", "the clause 8.5.1 applies", ""])
def test_anything_else_is_not_a_reference(text):
    assert _reference_key(text) is None


def test_romanian_reference_resolves_to_the_english_canonical():
    registry = _registry(("Clause 8.5.1", "CLAUSE"))
    assert registry.resolve("clauza 8.5.1") == ("Clause 8.5.1", "CLAUSE")


def test_english_reference_resolves_to_the_romanian_canonical():
    registry = _registry(("Clauza 8.5.1", "CLAUSE"))
    assert registry.resolve("Clause 8.5.1") == ("Clauza 8.5.1", "CLAUSE")


def test_a_different_number_never_matches():
    registry = _registry(("Clause 8.5.1", "CLAUSE"))
    assert registry.resolve("clauza 8.5.2") != ("Clause 8.5.1", "CLAUSE")
    assert registry.resolve("clauza 8.5") != ("Clause 8.5.1", "CLAUSE")


def test_article_and_section_with_the_same_number_stay_separate():
    registry = _registry(("Article 5", "ARTICLE"), ("Section 5", "SECTION"))
    assert registry.resolve("articolul 5") == ("Article 5", "ARTICLE")
    assert registry.resolve("sectiunea 5") == ("Section 5", "SECTION")


def test_ambiguous_reference_is_not_guessed():
    # Two different entities that both normalise to "clause 8.5.1": resolving to either would be a guess.
    registry = _registry(("Clause 8.5.1", "CLAUSE"), ("Clauza 8.5.1", "STANDARD_CLAUSE"))
    assert registry._resolve_reference("clause 8.5.1", None) is None
    result = registry.resolve("cl. 8.5.1")
    assert result not in (("Clause 8.5.1", "CLAUSE"), ("Clauza 8.5.1", "STANDARD_CLAUSE"))


def test_index_follows_registrations_made_after_first_use():
    registry = _registry(("Clause 1.1", "CLAUSE"))
    assert registry.resolve("clauza 2.2") != ("Clause 2.2", "CLAUSE")
    registry._exact[_normalize("Clause 2.2")] = ("Clause 2.2", "CLAUSE")
    assert registry.resolve("clauza 2.2") == ("Clause 2.2", "CLAUSE")
