# GraphRAG — common developer workflows
# Usage: make <target>
# Requires: Python 3.11+, Docker (for services)

PYTHON    ?= python
PYTEST    ?= $(PYTHON) scripts/run_pytest.py
UVICORN   ?= $(PYTHON) -m uvicorn
PIP       ?= $(PYTHON) -m pip

.PHONY: help install install-dev lock test test-collect test-integration test-load test-all test-fuzz mutation lint semantic-model-check competency-questions-check sparql-conformance clean-snapshot-check \
	typecheck ci \
	terraform-fmt terraform-validate terraform-test terraform-security \
        api dashboard backup services-up services-down \
        community-rebuild re-embed entity-migrate smoke-test

# ── Meta ───────────────────────────────────────────────────────────────────────

help:          ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
	  | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-24s\033[0m %s\n", $$1, $$2}'

# ── Install ────────────────────────────────────────────────────────────────────

install:       ## Install all Python dependencies
	$(PIP) install -r requirements.txt

install-dev:   ## Install + development extras (pytest, pytest-asyncio, ruff, pip-tools)
	$(PIP) install -r requirements-dev.txt

lock:          ## Regenerate requirements.lock from requirements.txt (reproducible builds)
	pip-compile requirements.txt --output-file requirements.lock --strip-extras

# ── Testing ────────────────────────────────────────────────────────────────────

test:          ## Run unit tests only (fast, no live services)
	$(PYTEST) tests/unit/ -x

test-collect:   ## Collect every test with the deterministic plugin set
	$(PYTEST) --collect-only -q tests/

terraform-fmt:  ## Check Terraform formatting
	terraform -chdir=infra/terraform fmt -check -recursive

terraform-validate:  ## Validate Terraform without a backend
	terraform -chdir=infra/terraform init -backend=false
	terraform -chdir=infra/terraform validate -no-color

terraform-test:  ## Run provider-mocked Terraform invariant tests
	terraform -chdir=infra/terraform test -no-color

terraform-security:  ## Run Checkov when installed (no cloud credentials required)
	checkov -d infra/terraform --framework terraform

test-integration: ## Run integration tests (AsyncMock, no live services)
	$(PYTEST) tests/integration/ -v

test-load:     ## Run concurrency load tests
	$(PYTEST) tests/load/ -v

test-all:      ## Run the complete test suite
	$(PYTEST) tests/ -v

test-safety:   ## Run safety-path integration tests
	$(PYTEST) tests/integration/test_safety_paths.py -v

test-ops:      ## Run operational-path integration tests
	$(PYTEST) tests/integration/test_operational_paths.py -v

test-shacl:    ## Run SHACL/ontology validation tests (fast, no live services)
	$(PYTEST) tests/unit/test_shacl_validator.py tests/unit/test_ontology_lifecycle.py tests/unit/test_ontology_registry.py tests/unit/test_export_rdf.py tests/unit/test_relational_ingestion.py -v

test-fuzz:     ## Run property/fuzz invariants for protocol, mapping, and tenant boundaries
	$(PYTEST) tests/unit/test_property_invariants.py tests/unit/test_new_surface_invariants.py -q

mutation:      ## Mutate high-risk new adapters; inspect surviving mutants before merge
	$(PYTHON) -m mutmut run  # mutmut 3.x; targets come from [tool.mutmut] in pyproject.toml. Not supported on native Windows: use the manual "mutation" workflow (.github/workflows/ai-knowledge-graph-platform-mutation.yml) or WSL

# ── Lint ───────────────────────────────────────────────────────────────────────

lint:          ## Lint with ruff (fast, replaces flake8 + isort)
	$(PYTHON) -m ruff check graphrag/ api/ scripts/ tests/

lint-fix:      ## Auto-fix lint issues
	$(PYTHON) -m ruff check --fix graphrag/ api/ scripts/ tests/

typecheck:     ## Type-check with mypy (advisory: 108 pre-existing errors remain, not yet gated)
	-$(PYTHON) -m mypy graphrag/ api/ scripts/

# ── CI ─────────────────────────────────────────────────────────────────────────

ci:            ## The one command CI runs: lint + unit tests (no live services, no Docker)
	$(MAKE) semantic-model-check
	$(MAKE) competency-questions-check
	$(MAKE) lint
	$(MAKE) test

clean-snapshot-check: ## Archive the staged/HEAD tree and verify it in a fresh venv
	$(PYTHON) scripts/verify_energy_clean_snapshot.py

semantic-model-check: ## Fail when generated semantic artifacts (Energy, automotive, contextual knowledge) drift, or any diagnostic is error-severity
	$(PYTHON) -m graphrag.semantic_model compile ontology/models/energy-asset-intelligence.yaml --check --fail-on-error
	$(PYTHON) -m graphrag.semantic_model compile ontology/models/automotive-iatf-quality.yaml --check --fail-on-error
	$(PYTHON) -m graphrag.semantic_model compile ontology/models/contextual-knowledge.yaml --check --fail-on-error

competency-questions-check: ## Fail when a domain's competency-question Cypher references a type/relation no longer in its ontology YAML
	$(PYTHON) scripts/check_competency_questions.py

sparql-conformance: ## Run the SPARQL competency suite against the local rdflib baseline (pass --endpoint/--vendor to scripts/sparql_conformance.py for a live store)
	$(PYTHON) scripts/sparql_conformance.py

# ── Services ───────────────────────────────────────────────────────────────────

services-up:   ## Start Neo4j + Redis via Docker Compose
	docker compose up -d neo4j redis

services-down: ## Stop all Docker Compose services
	docker compose down

# ── API & Dashboard ────────────────────────────────────────────────────────────

api:           ## Start the FastAPI server (hot-reload, dev mode)
	$(UVICORN) api.main:app --reload --port 8000

dashboard:     ## Start the Dash admin dashboard in standalone mode (dev)
	$(PYTHON) -m graphrag.dashboard.app

# ── Maintenance scripts ────────────────────────────────────────────────────────

community-rebuild:  ## Rebuild stale communities for a tenant (TENANT= required)
	$(PYTHON) scripts/community_rebuild.py --tenant $(TENANT)

re-embed:      ## Re-embed entities with a new model (TENANT= MODEL= required)
	$(PYTHON) scripts/re_embed.py --tenant $(TENANT) --model $(MODEL)

entity-migrate: ## Migrate entity type (OLD_TYPE= NEW_TYPE= TENANT= required)
	$(PYTHON) scripts/entity_type_migration.py \
	  --old-type $(OLD_TYPE) --new-type $(NEW_TYPE) --tenant $(TENANT)

gremlin-query: ## Smoke-check a live Gremlin endpoint (TENANT= URL= optional, or set GREMLIN_URL)
	$(PYTHON) scripts/query_gremlin.py --tenant $(or $(TENANT),default) $(if $(URL),--url $(URL),)

smoke-test:    ## End-to-end stack health check: unit tests + demo + API ping (no live services needed)
	@echo "=== 1/3  Unit tests ==="
	$(PYTEST) tests/unit/ -q --no-header
	@echo "=== 2/3  Regulatory demo (mock mode) ==="
	$(PYTHON) scripts/demo_regulatory.py
	@echo "=== 3/3  API import check ==="
	$(PYTHON) -c "from api.main import app; print('API: ok')"
	@echo "=== Smoke test passed ==="

# kg_backup.py takes a required subcommand (backup | restore | list); both of
# these targets previously omitted it and died at argparse, and backup-s3
# passed a --s3-bucket flag that does not exist — S3 is addressed through the
# output path.
backup:        ## Export full graph to NDJSON (TENANT= required, OUTPUT= optional)
	$(PYTHON) scripts/kg_backup.py backup --tenant $(TENANT) --output $(or $(OUTPUT),./backup)

backup-s3:     ## Export graph to S3 (TENANT= S3_BUCKET= required, S3_PREFIX= optional)
	$(PYTHON) scripts/kg_backup.py backup --tenant $(TENANT) \
	  --output s3://$(S3_BUCKET)/$(or $(S3_PREFIX),graphrag)

restore:       ## Restore a graph from NDJSON (TENANT= INPUT= required)
	$(PYTHON) scripts/kg_backup.py restore --tenant $(TENANT) --input $(INPUT)

test-e2e:      ## Run live end-to-end tests (requires Docker for testcontainers)
	$(PYTEST) tests/e2e/ -v

.PHONY: eval-offline
eval-offline:   ## Offline evals and checks (no LLM, no cost): ER linkage, subgroups, licences
	$(PYTHON) scripts/eval_entity_resolution.py
	$(PYTHON) scripts/eval_subgroups.py
	$(PYTHON) scripts/check_licenses.py

.PHONY: bench
bench:          ## One-command, no-cost reproduction of the offline numbers (no LLM, Neo4j or network; writes nothing)
	$(PYTHON) scripts/validate_eval_datasets.py
	$(PYTHON) scripts/run_capability_eval.py
	$(PYTHON) scripts/eval_entity_resolution.py --set original --check
	$(PYTHON) scripts/eval_entity_resolution.py --set heldout --check
	$(PYTHON) scripts/eval_subgroups.py --check
	@echo "bench: offline checks passed. Retrieval, ablation and answer-quality numbers need Neo4j and a paid model and are NOT run here."
