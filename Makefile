PYTHON ?= .venv/bin/python

.PHONY: check check-live check-layout test coverage docs-deps submission clean

# Single verify command for the project.
check: test

test:
	$(PYTHON) -m pytest -q

# Opt-in network check: does https://pharmagnn.vercel.app still match this
# checkout? Nothing fails when a deploy is forgotten, so the stale build keeps
# serving its own fixtures and claim numbers to JMIR reviewers. Run after every
# deploy, and before pointing a reviewer at the URL.
check-live:
	PHARMAGNN_CHECK_LIVE_DEMO=1 $(PYTHON) -m pytest -q tests/test_live_demo_matches_repo.py

# Opt-in browser check: does the built bundle still lay out? Static tests cannot
# see a box tree, so a selector that matches nothing or an unbreakable SMILES
# string tearing a card open both pass review. Needs the cra CLI; it skips
# without one. Run before pointing a JMIR reviewer at the hosted URL.
check-layout:
	PHARMAGNN_CHECK_DEMO_LAYOUT=1 $(PYTHON) -m pytest -q tests/test_demo_layout_is_sound.py

coverage:
	$(PYTHON) -m coverage run --source=src,api -m pytest -q
	$(PYTHON) -m coverage report --show-missing

# Deliverable builders (PDF reports, slide decks, master notebook, demo recording).
# This venv is uv-managed and has no pip module, so `python -m pip` fails with
# "No module named pip". uv installs into it directly via --python.
docs-deps:
	uv pip install --python $(PYTHON) -r requirements-docs.txt

# JMIR submission bundle. Every file under paper/jmir/submission_package/ is
# generated, so a hand edit there is lost on the next rebuild. The guard that
# follows compares the rebuilt bundle against the manuscript on disk: the DOCX
# and the PDF proof are not byte-reproducible (their zip and PDF timestamps
# change on every build), so content is what is checked, not bytes.
submission:
	$(PYTHON) paper/jmir/build_jmir_submission.py
	$(PYTHON) -m pytest -q tests/test_submission_package_is_current.py

clean:
	rm -rf .coverage .pytest_cache
	find . -name __pycache__ -type d -not -path "./.venv/*" -exec rm -rf {} +
