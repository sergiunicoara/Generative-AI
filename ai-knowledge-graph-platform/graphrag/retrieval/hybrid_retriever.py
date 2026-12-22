"""Combine local + global search results with configurable weights and re-ranking."""

from __future__ import annotations

import asyncio
import contextvars
import hashlib
import time
from datetime import datetime, timedelta, timezone

import structlog

from graphrag.core.config import get_settings, resolve_tenant_config
from graphrag.core.llm_client import get_generation_route, get_llm
from graphrag.core.llm_utils import normalize_dashes
from graphrag.core.models import QueryResult, RetrievalStep
from graphrag.enterprise.access import acl_epoch
from graphrag.enterprise.models import AccessContext
from graphrag.core.prompt_security import escape_prompt_data, sanitize_untrusted
from graphrag.context_graph.models import (
    AgentRun, Case, CGEpisode, ConditionOperator, ContextManifest, Decision,
    DecisionOption, DecisionTrace, EpisodeRole, OptionDisposition,
    PolicyCondition, PolicyResult, PolicyRule, PolicyVersion, RunStatus,
)
from graphrag.context_graph.policy_engine import evaluate_policy
from graphrag.context_graph.repository import ContextGraphRepository
from graphrag.graph.contradiction_detector import ContradictionDetector
from graphrag.graph.neo4j_client import get_neo4j
from graphrag.retrieval.local_search import LocalSearch
from graphrag.retrieval.global_search import GlobalSearch
from graphrag.retrieval.context_builder import ContextBuilder
from graphrag.retrieval.agentic_retriever import AgenticRetriever
from graphrag.retrieval import answer_citations
from graphrag.retrieval.answer_policy import BASE_ANSWER_PROMPT, answer_prompt, apply_answer_policy
from graphrag.retrieval.fallback_policy import is_low_confidence as _is_low_confidence
from graphrag.retrieval.claim_verifier import ClaimVerifier
from graphrag.retrieval.query_rewriter import QueryRewriter
from graphrag.retrieval.feedback import RetrievalFeedbackService, apply_feedback_scores
from graphrag.retrieval.query_planner import retrieval_plan
from graphrag.retrieval.query_router import Route, enforced_overrides, route_query
from graphrag.retrieval import routing_metrics
from graphrag.retrieval.explanation import build_explanation
from graphrag.retrieval.adaptive_router import AdaptiveRetrievalRouter
from graphrag.retrieval.conflict_relevance import filter_relevant_conflicts
from graphrag.retrieval.sufficiency import assess_retrieval_sufficiency, abstention_message
from graphrag.retrieval.evidence_bundle import build_evidence_bundle
from graphrag.retrieval.evidence_level import not_assessed
from graphrag.observability.budgets import check_budget
from graphrag.observability.correlation import tenant_context
from graphrag.observability.cost_attribution import CostEvent, record_cost_event
from graphrag.retrieval.session_context import get_session_context
from graphrag.retrieval.query_cache import (
    QueryCacheContext,
    build_cache_key,
    get_query_cache,
)
from graphrag.retrieval.trajectory import (
    evidence_ids,
    graph_edge_ids,
    surfaces_for_mode,
    trajectory_from_steps,
)

log = structlog.get_logger(__name__)

# Bump whenever retrieval/prompt behavior changes: semantic answer-cache keys
# include this version, so answers generated before a named-document or
# grounding fix cannot mask the corrected retrieval path.
_PROMPT_VERSION = "hybrid-answer-v3"

# Compatibility export for the prompt-injection corpus. Runtime synthesis uses
# ``answer_prompt(cfg)`` so domain policy is resolved per tenant.
_ANSWER_PROMPT = BASE_ANSWER_PROMPT


# Set while the agentic fallback runs, so a fallback can never trigger another
# fallback (bounded, non-recursive; docs/query-routing.md).
_FALLBACK_ACTIVE: contextvars.ContextVar[bool] = contextvars.ContextVar("graphrag_fallback_active",
                                                                         default=False)

# Fallback label for tenants/datasets with no registered schema version.
_ONTOLOGY_VERSION = "platform/v1"


_SCHEMA_LOOKUP_TIMEOUT_S = 2.0
_SCHEMA_LOOKUP_BACKOFF_S = 30.0
_schema_lookup_failed_until = 0.0


async def _resolve_schema_version(tenant: str) -> str:
    """Active schema-registry version label for this tenant (provenance + cache key).

    Never raises and never stalls a query: the lookup is time-boxed, and after a
    failure it is skipped for a backoff window (the label then degrades to the
    legacy constant rather than blocking every query on an unreachable registry).
    """
    global _schema_lookup_failed_until
    now = time.monotonic()
    if now < _schema_lookup_failed_until:
        return _ONTOLOGY_VERSION
    try:
        from graphrag.core.config import get_settings
        from graphrag.graph.schema_registry import SchemaRegistry, dataset_id_for

        dataset_id = dataset_id_for(tenant, get_settings().ontology or {})
        label = await asyncio.wait_for(
            SchemaRegistry(get_neo4j()).active_label(tenant, dataset_id),
            timeout=_SCHEMA_LOOKUP_TIMEOUT_S,
        )
        return label or _ONTOLOGY_VERSION
    except Exception as exc:  # noqa: BLE001 - provenance must not fail a query
        _schema_lookup_failed_until = time.monotonic() + _SCHEMA_LOOKUP_BACKOFF_S
        log.warning("hybrid_retriever.schema_version_unavailable", error=str(exc)[:120])
        return _ONTOLOGY_VERSION


_NON_SEMANTIC_RETRIEVAL_KEYS = {
    "redis_url",
    "query_result_ttl_seconds",
    "semantic_answer_cache_enabled",
    "semantic_answer_cache_ttl_seconds",
    "session_store",
    "session_store_strict",
    "session_ttl_seconds",
    "trajectory_capture_enabled",
}

_RETRIEVAL_PROFILE_OVERRIDES: dict[str, dict] = {
    "full": {},
    "vector_only": {
        "bm25_enabled": False,
        "reranker_enabled": False,
        "multihop_depth": 0,
        "gnn_enabled": False,
        "pagerank_tiebreak_enabled": False,
        "authority_weighting_enabled": False,
        "feedback_ranking_enabled": False,
        "query_rewrite_enabled": False,
        "entity_context_enabled": False,
        "named_document_boost_enabled": False,
    },
    "text_hybrid": {
        "multihop_depth": 0,
        "gnn_enabled": False,
        "pagerank_tiebreak_enabled": False,
        "authority_weighting_enabled": False,
        "feedback_ranking_enabled": False,
        "entity_context_enabled": False,
        "named_document_boost_enabled": False,
    },
    "global_map_reduce": {"global_search_strategy": "map_reduce"},
    "dual_level_direct": {"global_search_strategy": "direct_context"},
}


def retrieval_profile_overrides(profile: str) -> dict:
    """Return a named, reproducible retrieval profile for evaluation."""
    try:
        return dict(_RETRIEVAL_PROFILE_OVERRIDES[profile])
    except KeyError as exc:
        raise ValueError(
            f"Unknown retrieval profile {profile!r}; expected one of "
            f"{', '.join(sorted(_RETRIEVAL_PROFILE_OVERRIDES))}"
        ) from exc


def _cache_retrieval_config(cfg: dict) -> dict:
    """Keep output-affecting retrieval knobs in the content-addressed key."""
    return {
        key: value for key, value in cfg.items()
        if key not in _NON_SEMANTIC_RETRIEVAL_KEYS
    }


def _record_answer_grounding(result) -> None:
    """Expose evidence coverage on the result and emit the grounding / non-current-evidence metrics."""
    explanation = result.explanation or {}
    grounding = explanation.get("grounding") or {}
    if grounding:
        result.evidence_coverage = grounding.get("grounding_ratio")
    non_current = sum(1 for i in explanation.get("evidence") or [] if i.get("current") is False)
    routing_metrics.record_answer_grounding(grounding, non_current_evidence=non_current)

class HybridRetriever:
    def __init__(self):
        cfg = get_settings()
        self._model_name = cfg.groq_model
        self._cfg = cfg.retrieval
        self._local = LocalSearch()
        self._global = GlobalSearch()
        self._context_builder = ContextBuilder()
        self._contradiction = ContradictionDetector(get_neo4j())
        self._model_version = cfg.groq_model
        self._agentic = AgenticRetriever(
            max_steps=self._cfg.get("agentic_max_steps", 4)
        )
        self._verifier = ClaimVerifier()
        self._rewriter = QueryRewriter()
        self._use_session_ctx = self._cfg.get("session_context_enabled", True)
        self._session_ctx = get_session_context() if self._use_session_ctx else None
        self._context_graph = ContextGraphRepository(get_neo4j())
        self._feedback = RetrievalFeedbackService(get_neo4j())
        self._adaptive_router = AdaptiveRetrievalRouter(
            get_neo4j(),
            minimum_samples=int(self._cfg.get("adaptive_router_minimum_samples", 5)),
            exploration_rate=float(self._cfg.get("adaptive_router_exploration_rate", 0.05)),
            latency_weight=float(self._cfg.get("adaptive_router_latency_weight", 0.12)),
        )

    async def _apply_retrieval_feedback(
        self, local_results: dict, tenant: str, cfg: dict,
    ) -> None:
        if not local_results or not cfg.get("feedback_ranking_enabled", True):
            return
        citation_ids: list[str] = []
        for chunk in local_results.get("chunks", []):
            citation_ids.append(str(chunk.get("chunk_id", "")))
            if chunk.get("_doc_name"):
                citation_ids.append(str(chunk["_doc_name"]))
            source = str(chunk.get("source", ""))
            if source:
                citation_ids.append(source.rsplit(".", 1)[0])
        try:
            scores = await self._feedback.scores(citation_ids, tenant)
            apply_feedback_scores(
                local_results, scores, float(cfg.get("feedback_ranking_weight", 0.10))
            )
        except Exception as exc:
            log.warning("hybrid_retriever.feedback_ranking_failed", error=str(exc)[:200])

    async def _record_context_trace(
        self, *, question: str, answer: str, tenant: str, query_id: str,
        mode: str, model_version: str, local_results: dict,
        cache_context: QueryCacheContext | None = None,
        valid_at: str | None = None,
        transaction_at: str | None = None,
        session_id: str = "",
        correlation_id: str = "",
        conflict_count: int = 0,
        schema_version: str = _ONTOLOGY_VERSION,
    ) -> str | None:
        """Persist the evidence-backed query decision for API/worker queries.

        Query IDs are stable across retries in the worker path, making the trace
        idempotent. Direct library calls without a query ID remain side-effect
        free, which keeps CLI and unit-test usage lightweight.
        """
        chunk_ids = list(dict.fromkeys(local_results.get("referenced_chunks", [])))
        if not query_id or not chunk_ids:
            return None
        digest = hashlib.sha256(f"{tenant}:{query_id}".encode()).hexdigest()[:20]
        decision_id = f"decision-query-{digest}"
        existing = await self._context_graph.load_trace(decision_id, tenant)
        if existing:
            return decision_id
        # Preserve the document lineage of retrieved chunks in the manifest so
        # a replay can show the same evidence at both KG levels.
        document_rows = await get_neo4j().run(
            "MATCH (c:Chunk {tenant: $tenant}) WHERE c.id IN $chunk_ids "
            "OPTIONAL MATCH (c)-[:PART_OF]->(d:Document {tenant: $tenant}) "
            "RETURN c.id AS chunk_id, "
            "coalesce(toString(c.updated_at), toString(c.created_at), 'v1') AS chunk_version, "
            "d.id AS document_id, "
            "coalesce(toString(d.updated_at), toString(d.ingested_at), 'v1') AS document_version",
            tenant=tenant,
            chunk_ids=chunk_ids,
        )
        chunk_version_by_id = {
            str(row["chunk_id"]): str(row.get("chunk_version") or "v1")
            for row in document_rows if row.get("chunk_id")
        }
        document_version_by_id = {
            str(row["document_id"]): str(row.get("document_version") or "v1")
            for row in document_rows if row.get("document_id")
        }
        document_ids = sorted(document_version_by_id)
        now = datetime.now(timezone.utc)
        later = now + timedelta(days=1)
        case = Case(
            id=f"case-query-{digest}", tenant=tenant, case_type="retrieval_query",
            title="Governed GraphRAG query", description=question,
            valid_from=now, valid_to=later, transaction_from=now, transaction_to=later,
        )
        run = AgentRun(
            id=f"run-query-{digest}", tenant=tenant, case_id=case.id,
            status=RunStatus.COMPLETED,
            actor_id="graphrag-retriever", model_provider="configured",
            model_version=model_version, prompt_version=_PROMPT_VERSION,
            correlation_id=correlation_id or query_id,
            valid_from=now, valid_to=later, transaction_from=now, transaction_to=later,
        )
        policy = PolicyVersion(
            id="policy-retrieval-evidence-v2", tenant=tenant,
            policy_id="retrieval-evidence", version="v2", title="Evidence-grounded retrieval",
            rules=[
                PolicyRule(
                    id="escalate-no-evidence", priority=10,
                    conditions=[PolicyCondition(
                        field="evidence_count", operator=ConditionOperator.LTE, value=0,
                    )],
                    result=PolicyResult.ESCALATE, reason_code="missing_evidence",
                    rationale="No governed evidence was retrieved.",
                ),
                PolicyRule(
                    id="escalate-unresolved-conflict", priority=20,
                    conditions=[PolicyCondition(
                        field="conflict_count", operator=ConditionOperator.GT, value=0,
                    )],
                    result=PolicyResult.ESCALATE, reason_code="unresolved_conflict",
                    rationale="Retrieved evidence contains an unresolved conflict.",
                ),
                PolicyRule(
                    id="allow-grounded-answer", priority=30,
                    conditions=[PolicyCondition(
                        field="evidence_count", operator=ConditionOperator.GT, value=0,
                    )],
                    result=PolicyResult.ALLOW, reason_code="evidence_captured",
                    rationale="The answer is backed by captured, tenant-scoped evidence.",
                ),
            ],
            default_result=PolicyResult.ESCALATE,
            enforcement_mode="advisory",
            valid_from=now, valid_to=later, transaction_from=now, transaction_to=later,
        )
        effective_session_id = session_id or f"query-{query_id}"
        episodes = [
            CGEpisode(
                id=f"episode-query-{digest}-user", tenant=tenant, run_id=run.id,
                session_id=effective_session_id, sequence=0, role=EpisodeRole.USER,
                episode_type="query", content=question,
                content_digest=hashlib.sha256(question.encode()).hexdigest(),
                source_system="api", correlation_id=run.correlation_id,
                valid_from=now, valid_to=later,
                transaction_from=now, transaction_to=later,
            ),
            CGEpisode(
                id=f"episode-query-{digest}-agent", tenant=tenant, run_id=run.id,
                session_id=effective_session_id, sequence=1, role=EpisodeRole.AGENT,
                episode_type="answer", content=answer,
                content_digest=hashlib.sha256(answer.encode()).hexdigest(),
                source_system="graphrag-retriever", correlation_id=run.correlation_id,
                valid_from=now, valid_to=later,
                transaction_from=now, transaction_to=later,
            ),
        ]
        retrieval_config: dict = {
            "query_id": query_id,
            "temporal_query": {
                "valid_at": valid_at,
                "transaction_at": transaction_at,
            },
        }
        if cache_context is not None:
            retrieval_config.update({
                "answer_cache_key": build_cache_key(question, tenant, cache_context),
                "cache_schema_version": cache_context.cache_schema_version,
                "corpus_revision": cache_context.corpus_revision,
                "requested_mode": cache_context.requested_mode,
                "model_route": cache_context.model_route,
                "effective_retrieval_config": cache_context.retrieval_config,
            })
        manifest = ContextManifest(
            id=f"manifest-query-{digest}", tenant=tenant, case_id=case.id, run_id=run.id,
            chunk_ids=chunk_ids,
            chunk_versions=[chunk_version_by_id.get(chunk_id, "v1") for chunk_id in chunk_ids],
            document_ids=document_ids,
            document_versions=[document_version_by_id[doc_id] for doc_id in document_ids],
            policy_version_ids=[policy.id], episode_ids=[episode.id for episode in episodes],
            model_provider="configured",
            model_version=model_version, prompt_version=_PROMPT_VERSION,
            retrieval_mode=mode, retrieval_config=retrieval_config, task_input=question,
            ontology_version=schema_version, valid_from=now, valid_to=later,
            transaction_from=now, transaction_to=later,
        ).with_integrity_hash()
        evaluation = evaluate_policy(
            policy,
            {"evidence_count": len(chunk_ids), "conflict_count": conflict_count},
            decision_id=decision_id,
            evaluation_id=f"policy-evaluation-query-{digest}",
        )
        selected_label = {
            PolicyResult.ALLOW: "answer",
            PolicyResult.DENY: "deny",
            PolicyResult.ESCALATE: "human_review",
        }[evaluation.result]
        selected_option_id = f"option-query-{digest}-{selected_label}"
        decision = Decision(
            id=decision_id, tenant=tenant, case_id=case.id, run_id=run.id,
            manifest_id=manifest.id, title="GraphRAG governed response",
            selected_option_id=selected_option_id,
            reason_code=evaluation.reason_code, rationale=evaluation.rationale,
            valid_from=now, valid_to=later, transaction_from=now, transaction_to=later,
        )
        options = [
            DecisionOption(
                id=f"option-query-{digest}-{label}", tenant=tenant, decision_id=decision.id,
                label=label,
                disposition=(OptionDisposition.SELECTED if label == selected_label
                             else OptionDisposition.REJECTED),
                reason_code=(evaluation.reason_code if label == selected_label
                             else "policy_alternative_rejected"),
                rationale=(answer[:500] if label == "answer"
                           else f"Disposition determined by policy result: {evaluation.result.value}."),
                valid_from=now, valid_to=later,
                transaction_from=now, transaction_to=later,
            )
            for label in ("answer", "deny", "human_review")
        ]
        try:
            return await self._context_graph.record_trace(DecisionTrace(
                case=case, run=run, manifest=manifest, episodes=episodes,
                policy_versions=[policy], policy_evaluations=[evaluation],
                options=options, decision=decision,
            ))
        except Exception as exc:
            # Retrieval availability must not depend on Context Graph maintenance.
            log.warning("context_graph.trace_persist_failed", query_id=query_id, error=str(exc)[:200])
            return None


    async def _structured_answer(self, question: str, tenant: str, decision, t0: float, *,
                                 query_id: str | None, correlation_id: str) -> QueryResult | None:
        """AGGREGATION route: answer from a fixed, allowlisted, read-only template.

        Rows are rendered deterministically (no LLM); every row's source document
        is cited. Returns None (normal retrieval continues) when the template
        yields nothing, so an empty structured result is never presented as an answer.
        """
        from graphrag.graph.controlled_query import ControlledQueryError, execute_controlled_query
        try:
            out = await execute_controlled_query(get_neo4j(), question, tenant=tenant)
        except ControlledQueryError:
            return None
        rows = out.get("rows") or []
        if not rows:
            return None
        lines = []
        citations: list[str] = []
        for row in rows:
            lines.append("- " + ", ".join(f"{k}: {v}" for k, v in row.items()
                                          if k not in ("source_doc_id",) and v not in (None, "", [])))
            if row.get("source_doc_id"):
                citations.append(str(row["source_doc_id"]))
        answer = f"{out['count']} result(s) for {out['intent']}:\n" + "\n".join(lines)
        result = QueryResult(
            question=question, answer=answer, citations=list(dict.fromkeys(citations)),
            latency_ms=(time.monotonic() - t0) * 1000, retrieval_mode="structured",
            model_version="none (deterministic template)", correlation_id=correlation_id,
            routing_reason=f"route:{decision.reason}", route=decision.route.value,
            route_reason=decision.reason,
        )
        result.explanation = {
            "answer": answer, "confidence": 1.0,
            "confidence_components": {"note": "deterministic template result; rows are the evidence"},
            "route": decision.route.value, "route_reason": decision.reason,
            "evidence": [{"id": f"row-{i}", "kind": "structured_row", "row": row,
                          "document_id": row.get("source_doc_id")} for i, row in enumerate(rows)],
            "citations": result.citations, "graph_paths": [], "inferences": [], "entity_resolution": [],
            "score_breakdown": {}, "schema_version": None,
            "fallback": {"triggered": False, "reason": None}, "insufficient_context": None,
            "structured_query": {"intent": out["intent"], "safety": out.get("safety")},
            "evidence_level": not_assessed(
                "structured rows carry no authority or currency information",
                documents=len({row.get("source_doc_id") for row in rows if row.get("source_doc_id")})),
            "contradictions": [],
            "limitations": [{"code": "structured_template",
                             "message": "Answered from a fixed read-only template; no text synthesis."},
                            {"code": "conflicts_not_checked",
                             "message": "Open conflicts are not looked up for template answers."}],
        }
        result.confidence = 1.0
        if query_id:
            result.query_id = query_id
        routing_metrics.record_latency("structured", result.latency_ms / 1000.0)
        return result

    async def retrieve_and_answer(
        self,
        question: str,
        mode: str = "hybrid",
        tenant: str = "default",
        session_id: str = "",
        query_id: str = "",
        valid_at: str | None = None,
        transaction_at: str | None = None,
        # False since 2026-10-11: superseded documents are excluded by default. Measured on the live aerospace
        # golden set: 30/34 with False (two runs, identical failures) vs 30/34 with True, AUT-03 unchanged.
        include_superseded: bool = False,
        retrieval_profile: str = "full",
        config_overrides: dict | None = None,
        correlation_id: str = "",
        access_context: AccessContext | None = None,
    ) -> QueryResult:
        t0 = time.monotonic()
        requested_mode = mode
        routing_reason = "explicit_mode"

        # Bitemporal default: an ordinary query with no valid_at supplied
        # previously reached Neo4j as `$valid_at IS NULL`, which short-
        # circuits the WHERE clause's valid_from/valid_to check to always-
        # true (neo4j_client.py's vector/chunk search Cypher) -- so expired
        # or not-yet-superseded-but-outdated evidence could enter results
        # for every "normal" query, not just explicit historical ones.
        # Ordinary queries should mean "as of right now" by default;
        # `explicit_temporal_query` is captured BEFORE this default is
        # applied so downstream logic that means "did the caller ask for a
        # specific point in time" (the agentic-fallback gate a few hundred
        # lines below) keeps its original meaning -- it must stay False for
        # a defaulted "now" query, since that's not what it was built to
        # detect.
        explicit_temporal_query = bool(valid_at or transaction_at)
        # Captured before the "now" default below so the cache key means
        # "no explicit valid_at" (stable — None every call) rather than the
        # microsecond-precision timestamp just assigned to `valid_at` for
        # retrieval. Using the defaulted value here made two back-to-back
        # identical queries build two different cache keys, so the semantic
        # answer cache never returned a hit for any caller that didn't pass
        # valid_at explicitly, while still paying for the corpus-state read
        # and the Redis write on every call (2026-09-23 audit finding).
        requested_valid_at = valid_at
        if valid_at is None:
            valid_at = datetime.now(timezone.utc).isoformat()

        with tenant_context(tenant):
            # Per-tenant config: merge this tenant's overrides over the global
            # retrieval defaults (mirrors LocalSearch.search — resolved from
            # self._cfg). Governs the knobs read below: query-rewrite gate, hybrid
            # weights, the context top_k that decides how many chunks reach the LLM,
            # claim verification, agentic fallback. Empty tenant_overrides ⇒ global.
            profile_overrides = retrieval_profile_overrides(retrieval_profile)
            # Evaluation adapters may compare declared route knobs without adding
            # another public retrieval mode. Callers must record these overrides
            # with their dataset/run metadata; they participate in the cache key.
            if config_overrides:
                profile_overrides = {**profile_overrides, **config_overrides}
            cfg = {**resolve_tenant_config(self._cfg, tenant), **profile_overrides}
            capture_trajectory = bool(cfg.get("trajectory_capture_enabled", True))
            access_context = access_context or AccessContext()
            acl_enforced = bool(get_settings().access_control.get("enabled", False))
            if acl_enforced:
                # Community summaries and agentic graph expansion are derived
                # artifacts. Until ACLs are materialized on them, avoid a
                # structural side channel and keep only filtered local retrieval.
                cfg = {**cfg, "agentic_fallback": False}
            if retrieval_profile == "vector_only":
                mode = "local"
                routing_reason = "retrieval_profile"
            plan = retrieval_plan(question)
            # Deterministic route (docs/query-routing.md). Recorded on every query;
            # route-specific retrieval is applied only under policy "enforce".
            route_decision = route_query(question, tenant=tenant, explicit_valid_at=requested_valid_at,
                                         has_session=bool(session_id))
            router_policy = str(cfg.get("query_router_policy", "observe")).lower()
            routing_metrics.record_route(route_decision.route.value, router_policy)
            log.info("hybrid_retriever.route", route=route_decision.route.value,
                     reason=route_decision.reason, policy=router_policy,
                     legacy_class=route_decision.legacy_class)
            if router_policy == "enforce" and requested_mode == "hybrid":
                route_overrides = enforced_overrides(route_decision, cfg)
                cfg = {**cfg, **route_overrides}
                profile_overrides = {**profile_overrides, **route_overrides}
                if route_decision.route is Route.TEMPORAL and route_decision.as_of and not requested_valid_at:
                    # Time-constrained retrieval: judge validity at the asked date.
                    valid_at = route_decision.as_of
                    explicit_temporal_query = True
            if mode == "hybrid" and cfg.get("query_planner_enabled", False):
                # Bug fix 2026-08-17 (found while diagnosing NEG-03, see
                # docs/audit-2026-08-13.md "What's left"): this block has computed
                # a per-query-class top_k since the planner/adaptive-router were
                # added, but every downstream self._local.search()/
                # self._global.search() call below passed config_overrides=
                # profile_overrides (the ORIGINAL, pre-planner dict) instead of
                # this updated `cfg` — so the computed top_k never reached
                # LocalSearch, and separately never touched `rerank_top_k`
                # either (a same-named but distinct cutoff LocalSearch's own
                # internal reranker and this function's context_builder call
                # both read independently). Net effect: query_planner_enabled
                # has been a no-op for top_k since it shipped — it correctly
                # switched `mode` (confirmed: query_class-appropriate steps like
                # "Graph expansion" do appear in live traces) but never widened
                # or narrowed how many chunks reach the LLM. Only "negative"
                # (added this session for NEG-03) is scoped tightly enough (1 of
                # 34 golden questions matches its trigger) to fix here with a
                # bounded, auditable blast radius; before touching this for
                # relational/contradiction/multi_hop too, rerun the full golden
                # eval — this exact lever has a documented regression history
                # (see rerank_top_k's and local_top_k's comments below in
                # settings.yml: A124/A125, and local_top_k=15 breaking AUT-02/
                # NEG-02 on 2026-08-14).
                if cfg.get("adaptive_router_enabled", True):
                    try:
                        route = await self._adaptive_router.choose(question, tenant)
                        mode = route.mode
                        routing_reason = route.reason
                        cfg = {**cfg, "local_top_k": route.top_k}
                    except Exception as exc:
                        mode = plan["mode"]
                        routing_reason = "planner_fail_open"
                        cfg = {**cfg, "local_top_k": plan["top_k"]}
                        log.warning("hybrid_retriever.adaptive_router_failed", error=str(exc)[:200])
                else:
                    mode = plan["mode"]
                    routing_reason = "keyword_planner"
                    cfg = {**cfg, "local_top_k": plan["top_k"]}
                if plan["query_class"] == "negative":
                    cfg = {**cfg, "rerank_top_k": cfg["local_top_k"]}
                    profile_overrides = {**profile_overrides, **cfg}
                log.info("hybrid_retriever.query_plan", query_class=plan["query_class"], mode=mode,
                         top_k=cfg["local_top_k"], fallback=plan["fallback"],
                         routing_reason=routing_reason)

            if (
                router_policy == "enforce"
                and route_decision.route is Route.AGGREGATION
                and route_decision.structured_intent
                and not acl_enforced
            ):
                structured = await self._structured_answer(question, tenant, route_decision, t0,
                                                           query_id=query_id, correlation_id=correlation_id)
                if structured is not None:
                    return structured

            from graphrag.retrieval.result_store import get_result_store
            _store = get_result_store() if query_id else None

            async def _step(msg: str):
                if _store and query_id:
                    await _store.push_progress(query_id, msg)

            answer_cache = None
            cache_invalidation_seq = 0
            cache_context = None
            schema_version = await _resolve_schema_version(tenant)
            if (
                query_id
                and not session_id
                and cfg.get("semantic_answer_cache_enabled", False)
            ):
                try:
                    corpus_state = await get_neo4j().get_corpus_state(tenant)
                    if not corpus_state.get("updating", False):
                        cache_invalidation_seq = int(corpus_state.get("invalidation_seq", 0))
                        cache_context = QueryCacheContext(
                            corpus_revision=int(corpus_state.get("revision", 0)),
                            requested_mode=requested_mode,
                            effective_mode=mode,
                            model_route=get_generation_route(),
                            prompt_version=_PROMPT_VERSION,
                            retrieval_config=_cache_retrieval_config(cfg),
                            ontology_version=schema_version,
                            valid_at=requested_valid_at,
                            transaction_at=transaction_at,
                            access_fingerprint=(access_context.fingerprint if acl_enforced else "tenant-default"),
                            acl_epoch=acl_epoch() if acl_enforced else 0,
                        )
                        answer_cache = await get_query_cache()
                        cached = await answer_cache.get(question, tenant, cache_context)
                        if cached:
                            result = QueryResult.model_validate(cached["result"])
                            result.query_id = query_id
                            result.question = question
                            result.cache_hit = True
                            result.cache_key = cached["cache_key"]
                            result.source_query_id = cached["source_query_id"]
                            result.source_trace_id = cached["source_trace_id"]
                            result.latency_ms = (time.monotonic() - t0) * 1000
                            result.correlation_id = correlation_id
                            result.routing_reason = routing_reason
                            result.route = route_decision.route.value
                            result.route_reason = route_decision.reason
                            await _step("Answer cache hit; original governed trace reused")
                            # Genuinely free -- a cache hit makes no LLM call.
                            record_cost_event(CostEvent(
                                tenant=tenant, stage="answer_cache", provider="redis",
                                model=result.model_version, cost_usd=0.0,
                                latency_ms=result.latency_ms,
                            ))
                            return result
                    else:
                        log.info("query_cache.bypassed_corpus_updating", tenant=tenant)
                except Exception as exc:
                    log.warning("query_cache.lookup_failed", tenant=tenant, error=str(exc)[:200])

            async def _store_governed_result(result: QueryResult, trace_id: str | None) -> None:
                if not answer_cache or not cache_context or not trace_id or not result.citations:
                    return
                # Targeted invalidation does not change the cache key, so an answer
                # computed before an invalidation must not be stored after it.
                try:
                    latest = await get_neo4j().get_corpus_state(tenant)
                except Exception:  # noqa: BLE001 - cannot prove freshness: do not cache
                    return
                if (
                    latest.get("updating", False)
                    or int(latest.get("revision", 0)) != cache_context.corpus_revision
                    or int(latest.get("invalidation_seq", 0)) != cache_invalidation_seq
                ):
                    log.info("query_cache.store_skipped_concurrent_invalidation", tenant=tenant)
                    return
                key = await answer_cache.set(
                    question,
                    tenant,
                    cache_context,
                    result.model_dump(mode="json"),
                    source_query_id=query_id,
                    source_trace_id=trace_id,
                    # Entity names, not citations: /kg/cache/invalidate is
                    # keyed by entity name, and citations are document labels
                    # that never matched it. Global-only answers have no local
                    # entities; the corpus revision in cache_context guards those.
                    entities_used=list(local_results.get("referenced_entities", [])),
                    chunks_used=list(local_results.get("referenced_chunks", [])),
                )
                result.cache_key = key
                result.source_query_id = query_id
                result.source_trace_id = trace_id

            local_results = {}
            global_results = {}

            # ── Stage 1: query rewrite ─────────────────────────────────────────────
            # Expand/normalize the query for retrieval only. The original `question`
            # is kept for answer synthesis and evaluation — we rewrite what we search
            # with, never what we answer or grade against. Fails open to `question`.
            search_query = question
            if cfg.get("query_rewrite_enabled", True):
                search_query = await self._rewriter.rewrite(question, tenant=tenant)
                if search_query != question:
                    await _step(f"📝 Query expanded → {search_query[:60]}")

            retrieval_t0 = time.monotonic()
            if mode == "hybrid":
                # Local and global search share no data dependency, so run them
                # concurrently instead of back-to-back — this hides global
                # search's latency behind local search's rather than adding to
                # it. TaskGroup (not gather) so a failing branch cancels its
                # sibling instead of leaving it orphaned.
                await _step("🔍 BM25 + vector search in graph...")
                await _step("🕸️ GNN scoring — 2-hop traversal...")
                await _step("🕸️ Graph expansion (Leiden communities)...")
                try:
                    async with asyncio.TaskGroup() as tg:
                        local_task = tg.create_task(
                            self._local.search(
                                search_query,
                                session_id=session_id,
                                tenant=tenant,
                                valid_at=valid_at,
                                transaction_at=transaction_at,
                                include_superseded=include_superseded,
                                config_overrides=profile_overrides,
                                access_context=access_context,
                            )
                        )
                        global_task = tg.create_task(
                            self._global.search(
                                search_query,
                                tenant=tenant,
                                valid_at=valid_at,
                                transaction_at=transaction_at,
                                config_overrides=profile_overrides,
                                access_context=access_context,
                                include_superseded=include_superseded,
                            )
                        )
                except ExceptionGroup as eg:
                    # TaskGroup always wraps failures in an ExceptionGroup, even a
                    # single one. rabbitmq_client.py logs type(exc).__name__ for
                    # DLQ diagnostics — unwrap the common single-failure case so
                    # that still sees the real exception type (e.g.
                    # APIStatusError), not "ExceptionGroup". Only a genuine
                    # double-failure (both branches raising at once) surfaces as
                    # a group.
                    if len(eg.exceptions) == 1:
                        raise eg.exceptions[0] from eg
                    raise
                local_results = local_task.result()
                global_results = global_task.result()
                n_reranked = cfg.get("rerank_top_k", 5)
                await _step(f"📊 Cross-encoder reranking → top {n_reranked} chunks")
            elif mode == "local":
                await _step("🔍 BM25 + vector search in graph...")
                await _step("🕸️ GNN scoring — 2-hop traversal...")
                local_results = await self._local.search(
                    search_query,
                    session_id=session_id,
                    tenant=tenant,
                    valid_at=valid_at,
                    transaction_at=transaction_at,
                    include_superseded=include_superseded,
                    config_overrides=profile_overrides,
                    access_context=access_context,
                )
                n_reranked = cfg.get("rerank_top_k", 5)
                await _step(f"📊 Cross-encoder reranking → top {n_reranked} chunks")
            elif mode == "global":
                await _step("🕸️ Graph expansion (Leiden communities)...")
                global_results = await self._global.search(
                    search_query,
                    tenant=tenant,
                    valid_at=valid_at,
                    transaction_at=transaction_at,
                    config_overrides=profile_overrides,
                    access_context=access_context,
                    include_superseded=include_superseded,
                )

            primary_step: RetrievalStep | None = None
            if capture_trajectory:
                local_evidence = evidence_ids(local_results)
                community_evidence = [
                    f"community:{identifier}"
                    for community in global_results.get("communities", [])
                    if (identifier := (
                        community.get("community_id")
                        or community.get("id")
                        or community.get("title")
                    ))
                ]
                observed_evidence = list(dict.fromkeys(local_evidence + community_evidence))
                primary_step = RetrievalStep(
                    step=1,
                    action="search",
                    query=search_query,
                    surfaces=surfaces_for_mode(
                        mode, has_global=bool(global_results.get("communities")),
                        text_enabled=bool(cfg.get("bm25_enabled", True)),
                        graph_enabled=bool(
                            cfg.get("multihop_depth", 2) > 0
                            or cfg.get("entity_context_enabled", True)
                            or cfg.get("gnn_enabled", True)
                        ),
                    ),
                    evidence_ids=observed_evidence,
                    new_evidence_ids=observed_evidence,
                    graph_edges=graph_edge_ids(local_results),
                    outcome="evidence_found" if observed_evidence else "no_evidence",
                    latency_ms=(time.monotonic() - retrieval_t0) * 1000,
                )

            await self._apply_retrieval_feedback(local_results, tenant, cfg)

            # Warn the LLM about entities in this result set that are the subject
            # of an open, unresolved contradiction — otherwise a disputed fact can
            # be retrieved and stated as settled with no signal it's contested.
            # Reuses referenced_entities already computed by LocalSearch.search()
            # — no extra retrieval-stage cost beyond the one Conflict lookup.
            conflicts: list[dict] = []
            if cfg.get("conflict_annotation_enabled", True):
                referenced_entities = local_results.get("referenced_entities", [])
                if referenced_entities:
                    conflicts = await self._contradiction.get_open_conflicts_for_entities(
                        referenced_entities, tenant=tenant
                    )
                    if conflicts:
                        await _step(f"⚠️ {len(conflicts)} unresolved conflict(s) flagged")

            await _step("✍️ Synthesising answer with LLM...")
            evidence_count = len(local_results.get("referenced_chunks", []))
            if evidence_count <= 0 or conflicts:
                policy_result = PolicyResult.ESCALATE
                policy_reason_code = (
                    "no_authorized_evidence" if evidence_count <= 0 and acl_enforced
                    else "missing_evidence" if evidence_count <= 0
                    else "unresolved_conflict"
                )
            else:
                policy_result = PolicyResult.ALLOW
                policy_reason_code = "evidence_captured"

            # Corpus document names, so ContextBuilder can resolve entity-form
            # citations ("AD 2024-01-02") back to the document they name
            # ("FAA-AD-2024-01-02") — see its build() comment. Fetched per query
            # rather than cached: the set changes on re-ingestion, and this
            # mirrors the existing per-query fetch the named-document boost
            # already does (local_search.py). Small indexed lookup. Fails open —
            # citations simply keep their pre-2026-08-17 form if it errors, since
            # a citation-naming refinement must never take down a query.
            document_names: list[str] = []
            try:
                document_names = await get_neo4j().get_document_filenames(
                    tenant=tenant, access_context=access_context,
                )
            except Exception as exc:  # noqa: BLE001 — cosmetic enrichment, never fatal
                log.warning("hybrid_retriever.document_names_failed", error=str(exc)[:160])

            context, citations, evidence = self._context_builder.build(
                local_results=local_results,
                global_results=global_results,
                document_names=document_names,
                weights=(
                    cfg.get("hybrid_weight_local", 0.6),
                    cfg.get("hybrid_weight_global", 0.4),
                ),
                top_k=cfg.get("rerank_top_k", 5),
                conflicts=conflicts,
                hop_reserved_slots=cfg.get("context_hop_reserved_slots", 0),
                hop_reserved_min_gnn=cfg.get("context_hop_reserved_min_gnn", 0.3),
                return_evidence=True,
            )

            gate_conflicts = conflicts
            if conflicts and cfg.get("conflict_relevance_filter_enabled", False):
                # Opt-in: only conflicts that plausibly affect THIS answer may block it. The annotation
                # shown to the model and the policy trace keep the full list.
                gate_conflicts, ignored_conflicts = filter_relevant_conflicts(
                    conflicts, question=question, chunks=local_results.get("chunks", []),
                    max_ranked_chunks=int(cfg.get("rerank_top_k", 5)),
                )
                if ignored_conflicts:
                    log.info("hybrid_retriever.conflicts_not_relevant",
                             ignored=len(ignored_conflicts), relevant=len(gate_conflicts))
            sufficiency = assess_retrieval_sufficiency(
                chunks=local_results.get("chunks", []),
                citations=citations,
                conflicts=gate_conflicts,
                min_evidence=int(cfg.get("retrieval_sufficiency_min_evidence", 1)),
                min_average_score=float(cfg.get("retrieval_sufficiency_min_average_score", 0.0)),
            )
            evidence_bundle = build_evidence_bundle(
                local_results=local_results,
                global_results=global_results,
                citations=citations,
                valid_at=valid_at,
                transaction_at=transaction_at,
            )
            sufficiency_enabled = cfg.get("retrieval_sufficiency_enabled", True)
            if not sufficiency.sufficient:
                routing_metrics.record_insufficient(sufficiency.reason_code)
            stale_chunks = sum(1 for c in local_results.get("chunks", [])
                               if isinstance(c.get("trust"), dict) and not c["trust"].get("current", True))
            routing_metrics.record_stale(stale_chunks)
            routing_metrics.record_expansion(sum(1 for c in local_results.get("chunks", [])
                                                 if c.get("path_length") or c.get("document_link")))
            if acl_enforced and not local_results.get("chunks") and not citations:
                routing_metrics.record_denial()
            if sufficiency_enabled:
                log.info("hybrid_retriever.retrieval_sufficiency", **sufficiency.as_dict())
                if not sufficiency.sufficient:
                    policy_result = PolicyResult.ESCALATE
                    policy_reason_code = sufficiency.reason_code

            # Abstention stays opt-in (plan D6) except when every piece of
            # evidence is stale: answering would present outdated facts as current.
            abstain_on_stale = (
                sufficiency.reason_code == "all_evidence_stale"
                and cfg.get("retrieval_sufficiency_abstain_on_stale", True)
            )
            # Opt-in answer-attributed citations: None leaves the prompt and the answer exactly as before.
            tag_plan = answer_citations.tag_plan(cfg, document_names)
            if tag_plan is None and cfg.get("answer_citation_tags_enabled", False):
                log.warning("hybrid_retriever.answer_tags_unavailable", documents=len(document_names),
                            cap=cfg.get("answer_citation_tags_max_documents", 50))
            prompt_cfg = {**cfg, "eval_citation_instruction": tag_plan[0]} if tag_plan else cfg
            cited: list[str] = []
            if (
                sufficiency_enabled
                and (cfg.get("retrieval_sufficiency_abstain_enabled", False) or abstain_on_stale)
                and not sufficiency.sufficient
            ):
                answer = abstention_message(sufficiency.reason_code)
                citations = []
                evidence = []
            else:
                answer = await get_llm().generate(
                    answer_prompt(prompt_cfg).format(
                        context=escape_prompt_data(sanitize_untrusted(context)),
                        question=question,
                    ),
                ) or "Insufficient context to answer this question."
            # See llm_utils.normalize_dashes — Groq's gpt-oss models write
            # document IDs/dates with U+2011 NON-BREAKING HYPHEN instead of
            # ASCII "-", found 2026-08-17 diagnosing golden-eval failures.
            answer = normalize_dashes(answer)
            answer, citations = apply_answer_policy(
                answer, context, question, citations, document_names, cfg,
            )
            if tag_plan:
                answer, cited, parsed_tags = answer_citations.attribute(answer, tag_plan[1])
                log.info("hybrid_retriever.answer_tags", prefixed=parsed_tags["n_prefixed"],
                         bare=parsed_tags["n_bare"], cited=len(cited))
            # `evidence` deliberately isn't re-derived to mirror this mutation
            # (dedup / aerospace regulatory-identifier grounding) — it documents
            # what was actually retrieved, a simpler and distinct contract from
            # "what survived policy grounding."

            # ── Claim verification — strip ungrounded sentences ────────────────────
            if cfg.get("claim_verification", False):
                answer, n_removed, n_checked = await self._verifier.verify_with_stats(answer, context)
                routing_metrics.record_claim_verification(n_checked, n_removed)
                if n_removed:
                    log.info("hybrid_retriever.claims_stripped", n_removed=n_removed)

            latency_ms = (time.monotonic() - t0) * 1000
            budget = check_budget("synthesis", latency_ms, 0.0)
            # This event's cost_usd is intentionally 0.0 -- it's stage-level
            # wall-clock latency tracking (provider/model here are static
            # config, not the real per-call provider that answered). The real,
            # non-zero per-call cost for the get_llm().generate() call above is
            # computed and emitted separately in
            # genai_telemetry._finish(), which has the actual response's
            # model/token counts. Don't treat this event's cost_usd as
            # authoritative for the synthesis stage.
            record_cost_event(CostEvent(
                tenant=tenant, stage="synthesis", provider="configured",
                model=self._model_version, cost_usd=0.0, latency_ms=latency_ms,
            ))
            if not budget["within_budget"]:
                log.warning("hybrid_retriever.budget_exceeded", **budget)

            # ── Record session turn with the real, FINAL answer ─────────────────────
            # Must run once, right before whichever branch actually returns, using
            # that branch's answer — not here, before the agentic fallback below has
            # a chance to replace `answer` with a different one. Recording here (as
            # this used to) persisted the pre-fallback answer even when the agentic
            # branch went on to override it, and was skipped entirely in `global`
            # mode (where `local_results` is always {}, so `and local_results` was
            # always falsy). See docs/archive/audits/audit-2026-09-23.md,
            # "Not fixed" #6.
            async def _record_turn(final_answer: str) -> None:
                if self._use_session_ctx and self._session_ctx and session_id:
                    # Best-effort, like the trace below: the answer is already
                    # computed, and raising here would requeue and re-run it.
                    try:
                        await self._session_ctx.record_turn(
                            session_id=session_id,
                            question=question,
                            answer=final_answer,
                            referenced_entities=local_results.get("referenced_entities", []),
                            referenced_chunks=local_results.get("referenced_chunks", []),
                            tenant=tenant,
                        )
                    except Exception as exc:
                        log.warning("hybrid_retriever.record_turn_failed", error=str(exc)[:200])

            # ── Agentic fallback ───────────────────────────────────────────────────
            # If the hybrid answer is low-confidence, hand off to the iterative
            # agent which re-searches sub-questions until it accumulates enough
            # context to answer confidently (solves multi-document reasoning).
            agentic_enabled = cfg.get("agentic_fallback", True) and not explicit_temporal_query
            if cfg.get("agentic_fallback", True) and explicit_temporal_query:
                log.info("hybrid_retriever.agentic_skipped", reason="temporal_query")
            # Per-tenant: when true, a hedging answer triggers the agent even if it
            # carried citations (see _is_low_confidence). Off by default.
            hedge_only = cfg.get("agentic_hedge_only_fallback", False)
            low_confidence = _is_low_confidence(
                answer, citations, require_no_citations=not hedge_only,
            )
            # An evidence-shortage abstention can benefit from iterative retrieval;
            # an unresolved conflict cannot, because more retrieval does not settle
            # competing evidence without an explicit review policy.
            low_confidence = low_confidence or (
                sufficiency_enabled
                and not sufficiency.sufficient
                and sufficiency.reason_code in {"insufficient_evidence", "low_evidence_score"}
            )
            # A planned multi-hop fallback must not be blocked merely because a
            # global-only search returned an incidental citation.  In that mode
            # `local_results` is intentionally empty, so the policy already says
            # we have no chunk-level evidence for the synthesized answer.  The
            # previous strict hedge-and-no-citation gate turned that explicit
            # planner decision into a one-citation refusal (AGT-02).
            planned_missing_evidence = (
                routing_reason in {
                    "keyword_planner", "planner_fail_open", "planner_cold_start",
                }
                and plan["fallback"] == "agentic"
                and policy_reason_code == "missing_evidence"
            )
            route_fallback = (
                router_policy == "enforce"
                and route_decision.route is Route.AMBIGUOUS
                and (not sufficiency.sufficient or not citations)
            )
            if agentic_enabled and _FALLBACK_ACTIVE.get():
                log.warning("hybrid_retriever.fallback_suppressed", reason="already_in_fallback")
            if agentic_enabled and not _FALLBACK_ACTIVE.get() and (
                low_confidence or planned_missing_evidence or route_fallback
            ):
                fallback_reason = (
                    "planned_missing_evidence" if planned_missing_evidence
                    else "ambiguous_route" if route_fallback and not low_confidence
                    else "low_confidence")
                routing_metrics.record_fallback(fallback_reason)
                log.info(
                    "hybrid_retriever.low_confidence",
                    answer_preview=answer[:80],
                    triggering=(
                        "planned_missing_evidence" if planned_missing_evidence
                        else "low_confidence"
                    ),
                )
                _fallback_token = _FALLBACK_ACTIVE.set(True)
                try:
                    result = await self._agentic.retrieve_and_answer(
                        question=question,
                        initial_context=context,
                        initial_citations=citations,
                        tenant=tenant,
                        session_id=session_id,
                    )
                finally:
                    _FALLBACK_ACTIVE.reset(_fallback_token)
                result.latency_ms += latency_ms
                result.query_id = query_id or result.query_id
                result.valid_at = valid_at
                result.transaction_at = transaction_at
                result.correlation_id = correlation_id
                result.routing_reason = routing_reason
                result.route = route_decision.route.value
                result.route_reason = route_decision.reason
                result.schema_version = schema_version
                result.explanation = build_explanation(
                    answer=result.answer, route=route_decision.to_dict(), local_results=local_results,
                    evidence=result.evidence, citations=result.citations,
                    sufficiency=sufficiency.as_dict(), schema_version=schema_version,
                    fallback={"triggered": True, "reason": fallback_reason},
                    acl_enforced=acl_enforced, router_policy=router_policy, conflicts=conflicts,
                    question=question,
                )
                result.confidence = result.explanation["confidence"]
                _record_answer_grounding(result)
                result.policy_result = policy_result.value
                result.policy_reason_code = policy_reason_code
                result.retrieval_sufficiency = sufficiency.as_dict()
                result.evidence_bundle = evidence_bundle.as_dict()
                if capture_trajectory:
                    agentic_steps = (
                        result.retrieval_trajectory.steps
                        if result.retrieval_trajectory else []
                    )
                    combined_steps = ([primary_step] if primary_step else []) + agentic_steps
                    combined_steps = [
                        step.model_copy(update={"step": index})
                        for index, step in enumerate(combined_steps, start=1)
                    ]
                    result.retrieval_trajectory = trajectory_from_steps(
                        query_class=plan["query_class"],
                        planned_mode=mode,
                        routing_reason=routing_reason,
                        steps=combined_steps,
                        completed_by=(
                            result.retrieval_trajectory.completed_by
                            if result.retrieval_trajectory else "agentic_fallback"
                        ),
                    )
                try:
                    trace_id = await self._record_context_trace(
                        question=question, answer=result.answer, tenant=tenant, query_id=query_id,
                        mode=result.retrieval_mode, model_version=result.model_version,
                        local_results=local_results, cache_context=cache_context,
                        valid_at=valid_at, transaction_at=transaction_at,
                        session_id=session_id, correlation_id=correlation_id,
                        conflict_count=len(conflicts), schema_version=schema_version,
                    )
                except Exception as exc:
                    # Optional lineage/eval side effect — must not fail an
                    # already-completed answer, or (via the RabbitMQ consumer's
                    # exception-triggers-requeue path) re-run the whole paid LLM
                    # pipeline for a query that already succeeded. See
                    # audit-2026-09-23.md, "Not fixed" #7.
                    log.warning("hybrid_retriever.record_context_trace_failed", error=str(exc)[:200])
                    trace_id = None
                # The agentic retriever can add evidence not represented in
                # local_results yet. Do not cache it until that complete evidence
                # set is available to the governed trace.
                result.source_trace_id = trace_id or ""
                await _record_turn(result.answer)
                try:
                    await self._adaptive_router.observe(
                        tenant=tenant, question=question, mode=mode,
                        latency_ms=result.latency_ms,
                        quality=1.0 if result.citations and not _is_low_confidence(
                            result.answer, result.citations, require_no_citations=False,
                        ) else 0.25,
                    )
                except Exception as exc:
                    log.warning("hybrid_retriever.route_observation_failed", error=str(exc)[:200])
                return result

            log.info("hybrid_retriever.done", mode=mode, latency_ms=round(latency_ms, 1))
            routing_metrics.record_latency(mode, latency_ms / 1000.0)

            result = QueryResult(
                question=question,
                answer=answer,
                # `context` is the full string fed to the synthesis LLM (local chunks +
                # entity context + global community knowledge). Using only local chunks
                # here caused RAGAS to judge claims grounded in "Community knowledge"
                # as unsupported (faithfulness=0.0 false negatives, e.g. AUT-03).
                contexts=[context] if context else [],
                citations=citations,
                cited=cited,
                evidence=evidence,
                latency_ms=latency_ms,
                retrieval_mode=mode,
                model_version=self._model_version,
                schema_version=schema_version,
                valid_at=valid_at,
                transaction_at=transaction_at,
                correlation_id=correlation_id,
                routing_reason=routing_reason,
                route=route_decision.route.value,
                route_reason=route_decision.reason,
                policy_result=policy_result.value,
                policy_reason_code=policy_reason_code,
                retrieval_sufficiency=sufficiency.as_dict(),
                evidence_bundle=evidence_bundle.as_dict(),
                retrieval_trajectory=(
                    trajectory_from_steps(
                        query_class=plan["query_class"],
                        planned_mode=mode,
                        routing_reason=routing_reason,
                        steps=[primary_step] if primary_step else [],
                        completed_by="synthesis",
                    )
                    if capture_trajectory else None
                ),
            )
            result.explanation = build_explanation(
                answer=result.answer, route=route_decision.to_dict(), local_results=local_results,
                evidence=result.evidence, citations=result.citations,
                sufficiency=result.retrieval_sufficiency, schema_version=schema_version,
                fallback={"triggered": False, "reason": None},
                acl_enforced=acl_enforced, router_policy=router_policy, conflicts=conflicts,
                question=question,
            )
            result.confidence = result.explanation["confidence"]
            _record_answer_grounding(result)
            if query_id:
                result.query_id = query_id
            try:
                trace_id = await self._record_context_trace(
                    question=question, answer=answer, tenant=tenant, query_id=query_id,
                    mode=mode, model_version=self._model_version, local_results=local_results,
                    cache_context=cache_context,
                    valid_at=valid_at, transaction_at=transaction_at,
                    session_id=session_id, correlation_id=correlation_id,
                    conflict_count=len(conflicts), schema_version=schema_version,
                )
            except Exception as exc:
                log.warning("hybrid_retriever.record_context_trace_failed", error=str(exc)[:200])
                trace_id = None
            await _store_governed_result(result, trace_id)
            await _record_turn(answer)
            try:
                await self._adaptive_router.observe(
                    tenant=tenant, question=question, mode=mode,
                    latency_ms=latency_ms,
                    quality=1.0 if citations and not _is_low_confidence(
                        answer, citations, require_no_citations=False,
                    ) else (0.5 if citations else 0.0),
                )
            except Exception as exc:
                log.warning("hybrid_retriever.route_observation_failed", error=str(exc)[:200])
            return result
