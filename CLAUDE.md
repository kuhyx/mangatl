## Commands

The test line runs through uv: `uv run --frozen` builds `.venv` from `uv.lock` (dev group included), so a fresh worktree needs no setup. Plain pip works too: `pip install -e ".[dev]"` (add `[ml]` only for integration tests / `make cover`).

- run: `./run.sh` (starts the llama.cpp + web user services; `./run.sh stop` releases VRAM)
- deploy: `scripts/deploy.sh` (pulls ~/src/mangatl, restarts the user units, exits 0 only when the LLM and web health checks pass)
- test: `uv run --frozen python -m pytest --no-cov`
- nightly: `scripts/nightly.sh`
- test-changed: `scripts/test_changed.sh`
- lint: n/a: dropped (kuhy, 2026-11-27)
- coverage: `.venv/bin/python -m pytest -q --cov --cov-branch --cov-report=xml`
- coverage-gaps: `coverage-gaps coverage.xml`
