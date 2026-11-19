PYTHON ?= .venv/bin/python

.PHONY: check test coverage docs-deps clean

# Single verify command for the project.
check: test

test:
	$(PYTHON) -m pytest -q

coverage:
	$(PYTHON) -m coverage run --source=src,api -m pytest -q
	$(PYTHON) -m coverage report --show-missing

# Deliverable builders (PDF reports, slide decks, master notebook, demo recording).
# This venv is uv-managed and has no pip module, so `python -m pip` fails with
# "No module named pip". uv installs into it directly via --python.
docs-deps:
	uv pip install --python $(PYTHON) -r requirements-docs.txt

clean:
	rm -rf .coverage .pytest_cache
	find . -name __pycache__ -type d -not -path "./.venv/*" -exec rm -rf {} +
