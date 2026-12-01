# Repository Audit

This audit describes the repository as found in the current migration state. Findings are based on tracked and workspace files, import relationships, test execution, and archive/legacy inventory.

## Executive summary

The repository has moved beyond a collection of versioned scripts. The active implementation is now distributed across named packages for the shot pipeline, caddie recommendations, database services, telemetry, vision, and exceptions.

The main structural risk is historical residue: many old scripts, backups, screenshots, generated logs, and calibration/runtime data remain in or near the checkout. A second risk is naming drift in compatibility modules and multiple retained live-control entry points.

## Active architecture

| Area | Primary files |
| --- | --- |
| Live control | [execution_engine.py](execution_engine.py), [start_agent.cmd](start_agent.cmd), [context_manager.py](context_manager.py), [game_state.py](game_state.py) |
| Shot pipeline | [agent/shot_pipeline.py](agent/shot_pipeline.py), [automation_core.py](automation_core.py), [terrain_handler.py](terrain_handler.py) |
| Vision | [vision_engine.py](vision_engine.py), [vision/](vision/), [automation_green_reader.py](automation_green_reader.py) |
| Capture and persistence | [shot_capture.py](shot_capture.py), [shot_store.py](shot_store.py), [round_manager.py](round_manager.py) |
| Database | [database/](database/), [database/schema.sql](database/schema.sql) |
| Telemetry | [telemetry/](telemetry/) |
| Recommendations | [caddie/recommendation_engine.py](caddie/recommendation_engine.py), [main.py](main.py) |

## Archive candidates

### Already isolated

Keep these directories outside normal imports and test discovery:

- [legacy/versions/](legacy/versions/) — numbered historical controller and shot-recorder versions
- [legacy/backups/](legacy/backups/) — pre-fix script snapshots
- [legacy/duplicates/](legacy/duplicates/) — duplicate historical variants
- [archive/](archive/) — repair snapshots, old backups, and historical controller files

They provide forensic history but should not be presented as maintained implementation.

### Runtime and generated data

Do not commit or use these as source:

- `.venv/` and installed packages
- `runtime_data/` and SQLite databases
- `automation_debug/` logs and diagnostic artifacts
- `calibration/learning/` machine-local learning state
- `.coverage`, coverage output, `.pyc`, and `__pycache__/`
- `.log` files and timestamped screenshots/captures

### Root-level candidates for a later removal phase

These may still have compatibility value. Remove or relocate only after confirming they have no import/caller usage:

| Candidate | Why it is historical or secondary |
| --- | --- |
| `automation_assistant.py`, `automation_putting_assistant.py`, `automation_multimonitor_assistant.py` | Alternate assistant/overlay entry points |
| `automation_putting_agent.py`, `automation_live_overlay.py`, `automation_live_overlay_threaded.py` | Specialized live UI variants |
| `automation_compat.py` | Compatibility wrapper around current and historical control concepts |
| `tools/automation_fix_*.py`, `tools/automation_install_wind_evidence.py` | One-time repair and installation utilities |
| `*_before_*.py`, `*_v*.py`, `automation_*_v*.py` | Version snapshots and experimental iterations |

## Duplicate and overlapping code

An exact byte comparison found one duplicate pair:

- [legacy/duplicates/automation_shot_v37 (1).py](<legacy/duplicates/automation_shot_v37 (1).py>)
- [legacy/duplicates/automation_shot_v37 (2).py](<legacy/duplicates/automation_shot_v37 (2).py>)

They have no active import role and should be consolidated or deleted after preserving Git history.

Broader conceptual duplication remains:

1. **Live assistants and overlay implementations** overlap in window detection, input guards, capture, OCR, and display behavior.
2. **History scripts** contain copies of former monoliths rather than reusable modules.
3. **Compatibility constants** preserve old names and diagnostics while the runtime has neutral names.
4. **One-time repair tools** overlap with the implemented calibration and compatibility modules.

No exact duplicate byte pair was found among active, non-archive Python modules.

## Migration strengths

- A guarded offline runner patches capture and input APIs.
- The 59-test focused suite passed with zero blocked native-I/O attempts.
- Replay and typed telemetry are idempotent and preserve unknown observations.
- Database service tests cover rollback, foreign keys, and exception translation.
- Runtime compatibility tests cover old artifacts and diagnostic-name fallback.
- The modular packages separate data, services, vision calibration, recommendations, and telemetry.

## Residual risks

- Historical directories are not documented with a lifecycle policy.
- Runtime, calibration, coverage, and database artifacts are easy to confuse with source.
- Live entry points can overlap; ownership and precedence are not immediately obvious.
- Some compatibility exports intentionally retain legacy behavior and should be removed only through caller analysis.
- Dependency boundaries allow packages to import root modules directly rather than only from stable package APIs.
- The focused suite is strong for migrated areas but does not replace controlled live validation.

## Recommended target structure

```text
src/automation_agent/
    app/
    control/
    vision/
    decision/
    telemetry/
    database/
    security/
tests/
fixtures/
docs/
scripts/
archive/             read-only historical migration evidence
```

The existing package layout is already close to this structure. The next phase should be incremental relocation, not a disruptive rewrite.
