PYTHON ?= python

.PHONY: help install lint format test cov demo track line multi bench clean

help:  ## List the available targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-8s %s\n", $$1, $$2}'

install:  ## Install the package with dev dependencies (editable)
	$(PYTHON) -m pip install -e ".[dev]"

lint:  ## Lint and check formatting (same as CI)
	ruff check .
	ruff format --check .

format:  ## Auto-format and fix lint issues
	ruff format .
	ruff check --fix .

test:  ## Run the test suite
	pytest

cov:  ## Run the tests with a coverage report
	pytest --cov --cov-report=term-missing

demo:  ## Regenerate the README GIFs in docs/
	$(PYTHON) -m visao demo

track:  ## Track a red object with the webcam
	$(PYTHON) -m visao rastrear --cor vermelho --camera 0

line:  ## Read the line with the webcam and print the error
	$(PYTHON) -m visao linha --camera 0 --mostrar-erro

multi:  ## Track every green object with an ID using the webcam
	$(PYTHON) -m visao multi --cor verde --camera 0

bench:  ## Measure latency and FPS of each task at 320x240, 640x480 and 1280x720
	$(PYTHON) -m visao benchmark

clean:  ## Remove caches and generated files
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov coverage.xml demo-ci *.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
