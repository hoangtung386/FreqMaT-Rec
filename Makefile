PY := .venv/bin/python

.PHONY: test lint format check

test:
	$(PY) -m pytest -q

lint:
	.venv/bin/ruff check .
	.venv/bin/ruff format --check .

format:
	.venv/bin/ruff check . --fix
	.venv/bin/ruff format .

check: lint test
