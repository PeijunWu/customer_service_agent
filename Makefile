# One interface for running, testing and releasing Loopp.
.PHONY: api web speech doctor test eval redteam audit lint export reset-local db-setup ingest calibrate test-pg hooks

api:       ## Run the API with auto-reload (SQLite unless DATABASE_URL is set)
	@command -v uv >/dev/null || { echo "uv is not installed. Install it with 'brew install uv' (or see https://docs.astral.sh/uv/), then run 'make api' again."; exit 1; }
	cd apps/api && uv run uvicorn app.main:app --reload --port 8000

web:       ## Run the web app at http://localhost:3000 (expects the API on :8000)
	cd apps/web && npm install && npm run dev

speech:    ## Run the local speech fallback natively (FunASR + Kokoro); set SPEECH_URL=http://127.0.0.1:8010 in .env
	cd apps/speech && uv run --python 3.11 $(if $(wildcard .env),--env-file ../../.env) --with-requirements requirements.txt python server.py --port 8010

test:      ## Backend tests; no API keys needed
	cd apps/api && uv run --extra dev pytest -q

eval:      ## Golden-set evaluation; report in evals/report-golden.md
	cd apps/api && uv run python -m app.evals golden

redteam:   ## Attack set and hijacked-model tests; report in evals/report-redteam.md
	cd apps/api && uv run --extra dev pytest -q tests/test_security.py && uv run python -m app.evals redteam

audit:     ## Dependency vulnerabilities and a secret scan
	cd apps/api && uv export --no-dev --no-emit-project -q -o /tmp/loopp-requirements.txt && uvx pip-audit -r /tmp/loopp-requirements.txt --disable-pip
	cd apps/web && npm audit --omit=dev
	./scripts/secret_scan.sh

db-setup:  ## Native Postgres: create the role, database and pgvector extension (PG_ADMIN_URL = a superuser connection)
	./scripts/db_setup.sh

ingest:    ## Build or refresh the policy index with the configured embedder, and print what is in it
	cd apps/api && uv run python -m app.ingest

calibrate: ## Suggest TAU_RETRIEVE for the configured embedder (run after changing EMBEDDING_PROVIDER)
	cd apps/api && uv run python -m app.ingest calibrate

test-pg:   ## Backend tests against Postgres + pgvector; LOOPP_TEST_PG = a superuser URL (a database per test, dropped afterwards)
	@test -n "$$LOOPP_TEST_PG" || { echo "Set LOOPP_TEST_PG, for example: LOOPP_TEST_PG=postgresql://localhost:5432/postgres make test-pg"; exit 1; }
	cd apps/api && uv run --extra dev pytest -q

reset-local: ## Remove conversations, notes, tickets and actions and reload the demo customers (SQLite or Postgres; asks first)
	@read -p "Remove all conversations, notes, tickets and actions from the configured database? [y/N] " a && [ "$$a" = y ] && cd apps/api && uv run python -m app.ingest reset-demo

hooks:     ## Turn on the pre-commit secret scan in this clone (git does not copy hook settings)
	git config core.hooksPath .githooks && echo "Pre-commit secret scan is on."

doctor:    ## Preflight: configuration, degraded features, and a tiny live call per configured provider
	cd apps/api && uv run python -m app.doctor

lint:
	cd apps/api && uv run --extra dev ruff check app tests

export:    ## Produce the code-only release repository in ../loopp-release
	./scripts/export_release.sh
