PYTHON ?= python3
MCP_PORT ?= 3000
API_PORT ?= 8000
EVAL_WORKERS ?= 1

.PHONY: help install test test-graph test-e2e demo api graph mcp-up mcp-down mcp-local mlflow-up mlflow-down mlflow-local api-real test-mcp eval-synthetic eval-synthetic-smoke eval-synthetic-benchmark eval-synthetic-report

help:
	@printf '%s\n' \
	  'make install     Install the project and all extras in the active environment' \
	  'make test        Run the full test suite and report skips' \
	  'make test-graph  Check the diagram specification and registered wiring' \
	  'make demo        Run the offline tutoring session' \
	  'make api         Serve the web app and mock API on 127.0.0.1:8000' \
	  'make api-real    Serve the web app with real adapters using .env' \
	  'make test-mcp    Fetch a real LeetCode task without calling the LLM' \
	  'make test-e2e    Run live HTTP and service checks with .env (LLM + MCP)' \
	  'make eval-synthetic-smoke  Run five live synthetic student stories' \
	  'make eval-synthetic        Run the 51 regular scenarios once' \
	  'make eval-synthetic-benchmark EVAL_WORKERS=4  Run 158 live evaluations including holdouts' \
	  'make eval-synthetic-report RUN=evals/runs/...  Render saved results offline' \
	  'make mcp-up      Build and start LeetCode MCP with Docker Compose' \
	  'make mcp-down    Stop the LeetCode MCP container' \
	  'make mcp-local   Run LeetCode MCP via Node.js on the host' \
	  'make mlflow-up   Start the local trace UI on 127.0.0.1:5001' \
	  'make mlflow-down Stop MLflow and keep its traces' \
	  'make mlflow-local Run the same MLflow server on the host via uvx' \
	  'make graph       Regenerate docs/workflow.svg (requires Graphviz dot)'

install:
	$(PYTHON) -m pip install -e ".[all]"

test:
	$(PYTHON) -m pytest -q -rs

test-graph:
	$(PYTHON) -m pytest -q tests/test_scheme_static.py tests/test_wiring_offline.py

demo:
	$(PYTHON) -m code_mentor.demo

api:
	CODE_MENTOR_MODE=mock $(PYTHON) -m uvicorn code_mentor.api:app --host 127.0.0.1 --port 8000

api-real:
	CODE_MENTOR_MODE=real $(PYTHON) -m uvicorn code_mentor.api:app --env-file .env --host 127.0.0.1 --port $(API_PORT)

test-mcp:
	CODE_MENTOR_RUN_LIVE_TESTS=1 $(PYTHON) -m dotenv -f .env run --no-override -- $(PYTHON) -m pytest -q -rs tests/test_real_services_opt_in.py::test_real_mcp_fetches_task

test-e2e:
	CODE_MENTOR_RUN_LIVE_TESTS=1 $(PYTHON) -m dotenv -f .env run --no-override -- $(PYTHON) -m pytest -q -rs tests/e2e tests/test_real_services_opt_in.py

eval-synthetic-smoke:
	$(PYTHON) -m evals.synthetic run --suite smoke

eval-synthetic:
	$(PYTHON) -m evals.synthetic run --suite all --workers $(EVAL_WORKERS)

eval-synthetic-benchmark:
	$(PYTHON) -u -m evals.synthetic run --suite benchmark --workers $(EVAL_WORKERS)

eval-synthetic-report:
	$(PYTHON) -m evals.synthetic report "$(RUN)"

mcp-up:
	docker compose up -d --build leetcode-mcp

mcp-down:
	docker compose stop leetcode-mcp

mcp-local:
	npx -y @jinzcdev/leetcode-mcp-server@1.5.1 --site global --transport http --host 127.0.0.1 --port $(MCP_PORT)

mlflow-up:
	docker compose up -d --wait mlflow

mlflow-down:
	docker compose stop mlflow

mlflow-local:
	mkdir -p .mlflow
	MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false uvx --from mlflow==3.19.0 mlflow server \
		--host 127.0.0.1 --port $${MLFLOW_PORT:-5001} --workers 1 \
		--backend-store-uri sqlite:///.mlflow/mlflow.db --artifacts-destination .mlflow/artifacts

graph:
	$(PYTHON) scripts/render_graph.py
