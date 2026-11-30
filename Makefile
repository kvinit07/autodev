VENV ?= .venv
BIN := $(VENV)/bin

.PHONY: install lint format typecheck test check eval serve docker clean

install: ; python3 -m venv $(VENV) && $(BIN)/python -m pip install -e ".[dev]"
lint: ; $(BIN)/ruff check . && $(BIN)/ruff format --check .
format: ; $(BIN)/ruff check . --fix && $(BIN)/ruff format .
typecheck: ; $(BIN)/mypy src
test: ; $(BIN)/python -m pytest
check: lint typecheck test
eval: ; $(BIN)/autodev eval --out eval-results
serve: ; $(BIN)/autodev serve --port 8000
docker: ; docker build -t autodev:local .
clean: ; rm -rf .autodev eval-results .mypy_cache .ruff_cache build dist *.egg-info
