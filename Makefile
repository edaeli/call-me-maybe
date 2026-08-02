FUNCTIONS ?= data/input/functions_definition.json
INPUT     ?= data/input/function_calling_tests.json
OUTPUT    ?= data/output/function_calling_results.json

MYPY_FLAGS = --warn-return-any --warn-unused-ignores \
             --ignore-missing-imports --disallow-untyped-defs \
             --check-untyped-defs

.PHONY: install run debug clean lint lint-strict test help

help:
	@echo "install      install dependencies with uv"
	@echo "run          run the function calling pipeline"
	@echo "debug        run the pipeline under pdb"
	@echo "lint         flake8 + mypy"
	@echo "lint-strict  flake8 + mypy --strict"
	@echo "test         run the test suite"
	@echo "clean        remove caches and generated output"

install:
	uv sync

run:
	uv run python -m src \
		--functions_definition $(FUNCTIONS) \
		--input $(INPUT) \
		--output $(OUTPUT)

debug:
	uv run python -m pdb -m src \
		--functions_definition $(FUNCTIONS) \
		--input $(INPUT) \
		--output $(OUTPUT)

lint:
	uv run flake8 .
	uv run mypy . $(MYPY_FLAGS)

lint-strict:
	uv run flake8 .
	uv run mypy . --strict

test:
	uv run pytest -q

clean:
	rm -rf __pycache__ */__pycache__ */*/__pycache__
	rm -rf .mypy_cache .pytest_cache .ruff_cache
	rm -rf data/output
	find . -name '*.pyc' -delete
