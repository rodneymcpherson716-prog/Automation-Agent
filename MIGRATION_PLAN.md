# Production Migration Plan

This plan converts the repository into a clean, recruiter-ready project while preserving compatibility and evidence. Execute each phase as a separate commit or pull request.

## Before starting

Create a backup branch or commit. Record baseline test results and preserve local calibration/runtime data outside Git.

```powershell
git add -A
git diff --cached --stat
python -B run_offline_tests.py
```

Do not run live input until all safety guards have passed.

## Phase 1 — Baseline and classification

1. Inventory tracked files with `git ls-files`.
2. Confirm package imports and live entry points:
   - `execution_engine.py`
   - `main.py`
   - `start_agent.cmd`
3. Document each root-level `automation_*.py` file as active, compatibility, repair utility, or historical.
4. Snapshot generated databases, screenshots, logs, and private calibration outside the repository.
5. Update `.gitignore` so virtual environments, coverage output, logs, databases, and runtime state cannot be committed.

**Exit criteria:** no new runtime or personal data appears in `git status`.

## Phase 2 — Archive historical code

1. Keep [legacy/](legacy/) and [archive/](archive/) intact for one migration cycle.
2. Add `README.md` files in those directories explaining their read-only status and origin.
3. Confirm the exact duplicate pair has no callers:
   - [legacy/duplicates/automation_shot_v37 (1).py](<legacy/duplicates/automation_shot_v37 (1).py>)
   - [legacy/duplicates/automation_shot_v37 (2).py](<legacy/duplicates/automation_shot_v37 (2).py>)
4. Remove the duplicate copy through Git only after confirming its history is unnecessary.
5. Exclude archives from test discovery and packaging.

**Exit criteria:** application tests discover only maintained `test_*.py` modules.

## Phase 3 — Consolidate live entry points

1. Name `execution_engine.py` as the sole documented live controller entry point.
2. Retain compatibility wrappers only for names proven to have external callers.
3. Move shared window detection, activation, capture, and stop guards into `control/` or `agent/`.
4. Keep one implementation of each overlay and assistant surface.
5. Add a startup preflight that reports missing dependencies, Tesseract, calibration, window geometry, and database state.

**Exit criteria:** one live launch command, one documented observe/check flow, and no silent fallback that sends input.

## Phase 4 — Package boundaries

Move or wrap modules in this order:

1. Windows I/O and input into `control/`
2. Vision/OCR/calibration under `vision/`
3. Shot and turn decisions under `agent/` or `decision/`
4. Persistence under `database/`
5. Event models and analytics under `telemetry/`
6. Repository startup and configuration under `app/`

For each move:

1. Create package exports.
2. Update imports.
3. Run focused tests.
4. Run offline discovery.
5. Remove the compatibility shim only after its callers are gone.

**Exit criteria:** no circular imports and no active module depends on a numbered or backup script.

## Phase 5 — Testing and quality gates

1. Keep native capture and Windows input patched in the offline runner.
2. Add a CI workflow for:
   - Python compilation
   - JSON and schema validation
   - SQLite integrity
   - focused and full offline tests
   - coverage reporting
   - secret/dependency scanning
3. Publish a coverage baseline, then set ratcheting thresholds.
4. Separate unit, integration, replay, and live/safety tests.
5. Require synthetic fixtures for all outcome and result tests.

**Exit criteria:** clean clone plus CI passes on Python 3.11 and 3.12.

## Phase 6 — Security and safe operation

1. Use fail-closed behavior for missing turn, focus, calibration, and geometry evidence.
2. Define and test a single emergency-stop path.
3. Never log credentials or personal user data.
4. Generate runtime identifiers and timestamps consistently.
5. Scrub screenshots before sharing; remove data containing usernames or private identifiers.
6. Pin dependencies and add a lock or hash-verified artifact workflow.
7. Review subprocess, file-path, OCR, database, and Windows API boundaries.

**Exit criteria:** a threat model, dependency inventory, safe defaults, and live-operation checklist are checked in.

## Phase 7 — Recruiter-ready release

1. Replace root-level operational notes with a concise `docs/` index.
2. Keep only one setup path in the README.
3. Add an architecture diagram, safety model, and test evidence.
4. Add screenshots only after redacting personal data.
5. Add release tags and a changelog.
6. Add a license if redistribution is intended.
7. Finalize this migration status:
   - active
   - compatibility
   - archived
   - removed

**Exit criteria:** a clean first-time clone can run the demo and offline suite without private calibration files.
