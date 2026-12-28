PYTHON ?= python3
EVAL_WORKERS ?= 1

.PHONY: help install test test-graph test-e2e test-e2e-live test-browser-live test-s16 demo api graph mcp-up mcp-down mlflow-up mlflow-down api-real test-mcp eval-synthetic eval-synthetic-list eval-synthetic-smoke eval-synthetic-benchmark eval-synthetic-report

help:
	@printf '%s\n' \
	  'make install     Install the project and all extras in the active environment' \
	  'make test        Run offline tests in Docker Compose' \
	  'make test-graph  Check the diagram specification and registered wiring' \
	  'make demo        Run the offline tutoring session' \
	  'make api         Serve the web app and mock API on 127.0.0.1:8000' \
	  'make api-real AUTH=api|chatgpt  Serve with real adapters and Compose MCP' \
	  'make test-mcp    Fetch a real LeetCode task without calling the LLM' \
	  'make test-e2e    Run isolated mock HTTP and Chromium checks' \
	  'make test-e2e-live AUTH=api|chatgpt  Run paid HTTP and adapter checks' \
	  'make test-browser-live AUTH=api|chatgpt  Run the live browser scenarios' \
	  'make test-s16 AUTH=api|chatgpt  Run the live S16 browser scenario' \
	  'make eval-synthetic-list   List synthetic stories offline' \
	  'make eval-synthetic-smoke  Run five live synthetic student stories' \
	  'make eval-synthetic        Run the 51 regular scenarios once' \
	  'make eval-synthetic-benchmark EVAL_WORKERS=4  Run 158 live evaluations including holdouts' \
	  'make eval-synthetic-report RUN=evals/runs/...  Render saved results offline' \
	  'make mcp-up      Build and start LeetCode MCP with Docker Compose' \
	  'make mcp-down    Stop the LeetCode MCP container' \
	  'make mlflow-up   Start the local trace UI on 127.0.0.1:5001' \
	  'make mlflow-down Stop MLflow and keep its traces' \
	  'make graph       Regenerate docs/workflow.svg (requires Graphviz dot)'

install:
	$(PYTHON) -m pip install -e ".[all]"

test:
	sh scripts/compose-test.sh unit

test-graph:
	sh scripts/compose-test.sh graph

demo:
	sh scripts/compose-test.sh demo

api:
	docker compose --env-file /dev/null up --build api

api-real:
	sh scripts/compose-test.sh dev-real

test-mcp:
	sh scripts/compose-test.sh mcp

test-e2e:
	sh scripts/compose-test.sh mock

test-e2e-live:
	sh scripts/compose-test.sh live

test-browser-live:
	sh scripts/compose-test.sh browser-live

test-s16:
	sh scripts/compose-test.sh s16

eval-synthetic-list:
	sh scripts/compose-test.sh list

eval-synthetic-smoke:
	AUTH=chatgpt sh scripts/compose-test.sh eval --suite smoke

eval-synthetic:
	AUTH=chatgpt sh scripts/compose-test.sh eval --suite all --workers "$(EVAL_WORKERS)"

eval-synthetic-benchmark:
	AUTH=chatgpt sh scripts/compose-test.sh eval --suite benchmark --workers "$(EVAL_WORKERS)"

eval-synthetic-report:
	sh scripts/compose-test.sh report

mcp-up:
	docker compose up -d --build --wait leetcode-mcp

mcp-down:
	docker compose stop leetcode-mcp

mlflow-up:
	docker compose up -d --wait mlflow

mlflow-down:
	docker compose stop mlflow

graph:
	$(PYTHON) scripts/render_graph.py
