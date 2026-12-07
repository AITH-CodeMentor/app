PYTHON ?= python3

.PHONY: help install test test-graph demo api graph

help:
	@printf '%s\n' \
	  'make install     Install the project and all extras in the active environment' \
	  'make test        Run the full test suite and report skips' \
	  'make test-graph  Check the diagram specification and registered wiring' \
	  'make demo        Run the offline tutoring session' \
	  'make api         Serve the web app and mock API on 127.0.0.1:8000' \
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

graph:
	$(PYTHON) scripts/render_graph.py
