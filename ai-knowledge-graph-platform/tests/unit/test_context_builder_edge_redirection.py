"""Relationship-redirection sensitivity: ContextBuilder.build() must follow a changed edge
target, not leftover node text (roadmap "third graph-community feed review", 2026-12-02).

The metamorphic relation under test: hold every node (chunks, entity names, entity
properties) byte-identical between two scenarios, and change only the target of one
entity-edge. A context assembler that is actually using the edge, rather than guessing
from node text already seen elsewhere, must surface the new target and drop the old one.

This is deliberately scoped to ContextBuilder, not a live Neo4j graph or a model call: it
tests the mechanism graph-aware profiles (``full``) rely on that vector-only retrieval does
not have (``entity_edges`` is empty for a profile with no graph traversal), which is exactly
the distinction the roadmap item raises. Wiring this into a live aerospace golden-set
fixture pair (mutating the Neo4j graph and running a full ``retrieve_and_answer``) is a
separate, infrastructure- and cost-bearing step not attempted here.
"""
from __future__ import annotations

from graphrag.retrieval.context_builder import ContextBuilder


def _local(chunks: list[dict], entity_edges: list[dict] | None = None) -> dict:
    return {"chunks": chunks, "entities": [], "entity_edges": entity_edges or []}


# Node content is identical across every scenario below: same chunk, same entity names
# anywhere they appear in chunk text. Only the edge's target changes.
CHUNKS = [{"chunk_id": "c1", "text": "FAA-AD-2024-01-02 governs the affected part.",
          "final_score": 0.9}]


def _edge(tgt: str, **extra) -> dict:
    return {"src": "FAA-AD-2024-01-02", "relation": "SUPERSEDES", "tgt": tgt, **extra}


class TestRelationshipRedirectionIsFollowed:
    """Same nodes, a redirected edge: the context must track the new target."""

    def test_the_context_names_the_new_target_not_the_old_one(self):
        before, _ = ContextBuilder().build(_local(CHUNKS, [_edge("FAA-AD-2022-03-07")]), {})
        after, _ = ContextBuilder().build(_local(CHUNKS, [_edge("FAA-AD-2020-05-11")]), {})

        assert "FAA-AD-2022-03-07" in before and "FAA-AD-2020-05-11" not in before
        assert "FAA-AD-2020-05-11" in after and "FAA-AD-2022-03-07" not in after

    def test_the_redirected_target_is_cited_and_the_old_one_is_not(self):
        _, before_citations = ContextBuilder().build(_local(CHUNKS, [_edge("FAA-AD-2022-03-07")]), {})
        _, after_citations = ContextBuilder().build(_local(CHUNKS, [_edge("FAA-AD-2020-05-11")]), {})

        assert "FAA-AD-2022-03-07" in before_citations and "FAA-AD-2020-05-11" not in before_citations
        assert "FAA-AD-2020-05-11" in after_citations and "FAA-AD-2022-03-07" not in after_citations

    def test_only_the_edge_section_changes_the_node_text_is_untouched(self):
        """Redirecting the edge must not perturb anything derived from node content alone."""
        before, _ = ContextBuilder().build(_local(CHUNKS, [_edge("FAA-AD-2022-03-07")]), {})
        after, _ = ContextBuilder().build(_local(CHUNKS, [_edge("FAA-AD-2020-05-11")]), {})

        chunk_line = "FAA-AD-2024-01-02 governs the affected part."
        assert chunk_line in before and chunk_line in after
        # Strip the one line that is allowed to differ (the edge line itself) and the rest
        # of the assembled context must be identical character for character.
        strip_edge = lambda text, target: "\n".join(          # noqa: E731
            line for line in text.splitlines() if target not in line)
        assert strip_edge(before, "FAA-AD-2022-03-07") == strip_edge(after, "FAA-AD-2020-05-11")

    def test_a_profile_with_no_entity_edges_cannot_spuriously_react_to_a_redirect(self):
        """vector_only supplies no entity_edges at all, so it has nothing to redirect: the
        metamorphic relation holds trivially there (same nodes -> identical context),
        which is the comparison point for a profile that DOES traverse the graph."""
        before, before_citations = ContextBuilder().build(_local(CHUNKS, []), {})
        after, after_citations = ContextBuilder().build(_local(CHUNKS, []), {})

        assert before == after and before_citations == after_citations
        assert "FAA-AD-2022-03-07" not in before and "FAA-AD-2020-05-11" not in before

    def test_redirecting_to_the_same_target_changes_nothing(self):
        """Control: a "redirect" to the identical target is not a redirect at all."""
        first, _ = ContextBuilder().build(_local(CHUNKS, [_edge("FAA-AD-2022-03-07")]), {})
        second, _ = ContextBuilder().build(_local(CHUNKS, [_edge("FAA-AD-2022-03-07")]), {})
        assert first == second
