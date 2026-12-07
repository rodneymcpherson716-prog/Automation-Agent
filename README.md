# Automation Agent

[![CI](https://github.com/rodneymcpherson716-prog/Automation-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/rodneymcpherson716-prog/Automation-Agent/actions/workflows/ci.yml)

I built a Python controller that reads a golf game's screen, checks whose turn it is, and records why it takes a shot or waits.

The hardest part was handling screens that were *almost* readable. In one real failure, the controller read `282` on screen while clipping the `YDS` unit—and because the selected driver also showed a `282`-yard range, reading the wrong region could produce the right number by accident and look like success. I reproduced the failure from saved frames and added [`test_erased_target_yards_unit_does_not_fall_back_to_matching_driver_range`](test_observation.py#L196) in [`test_observation.py`](test_observation.py), erasing only `YDS` while leaving the `282`-yard club range visible to prove the controller withholds the swing.

## Key Skills Demonstrated

- **Python & state-machine engineering** (Python 3.11–3.13, modular boundaries, fail-closed guards)
- **Computer vision & parallel OCR** (`OpenCV`, `Tesseract`, `MSS`, `1288×728` & `1920×1080` alignment)
- **Input validation, audit trails & recovery** (two-frame stability, `<= 4s` freshness budgets, `F9` watchdog, bounded recovery)
- **Automated testing & CI/CD** (**[181 tests across 19 CI suites](https://github.com/rodneymcpherson716-prog/Automation-Agent/actions/workflows/ci.yml)**, `ruff`, `bandit`, `pip-audit`)
- **SQLite telemetry & replay** (atomic transactions, idempotent run replay, structured JSON/CSV exports)

## Verify in 60 seconds (for reviewers & recruiters)

No target application, Windows desktop, or Tesseract installation is required to verify the core system:

- **Zero-install check (Python 3.11+ stdlib only, ~5s):** replays synthetic telemetry fixtures into a temporary SQLite database, verifies the fail-closed safety guard, and runs **21** stdlib unit tests:

```powershell
python scripts/recruiter_demo.py --stdlib-only
```

Sample output (note the explicit distinction between a **verified miss** and an **unknown** outcome when evidence is insufficient):

```text
Replayed fixtures/telemetry_demo -> 2 shot captures, 18 audit events
Fail-closed safety guard verified -> "Automatic bunker swing requires calibration"
Putt analytics bands -> 5 ft make rate: 100% (n=1), 10 ft make rate: 0% (n=1), 20 ft unknown: 1
Ran 21 tests in 4.209s — OK
```

- **Full CI offline regression suite (~40s after `pip install -r requirements.txt`):** runs **[181 tests across 19 suites](https://github.com/rodneymcpherson716-prog/Automation-Agent/actions/workflows/ci.yml)** with Win32 input and screen capture hard-blocked at the boundary (`0` native input attempts):

```powershell
python scripts/recruiter_demo.py --full
```

## Architecture

```mermaid
flowchart LR
    Screen[Screen Capture] --> Read[Parallel OCR & HUD Extraction]
    Read --> Validate[Fail-Closed Turn & Readiness Guards]
    Validate --> Plan[Decision & Power Planning]
    Plan --> Stroke[Guarded Input Execution]
    Stroke --> Verify[Outcome & Motion Verification]
    Validate --> Audit[SQLite Telemetry & Audit Replay]
    Plan --> Audit
    Verify --> Audit
```

## What I Verified

| Evidence Layer | What It Proves | How to Check |
| --- | --- | --- |
| **Offline CI tests** | 181 deterministic tests across 19 suites (state guards, planning, SQLite transactions, multiplayer arbitration) with Win32 input & MSS capture blocked (`0` native attempts) | [GitHub Actions CI](https://github.com/rodneymcpherson716-prog/Automation-Agent/actions/workflows/ci.yml) · `python scripts/recruiter_demo.py --full` |
| **Saved-frame replay** | Clipped-unit targets (`282` with erased `YDS`), stippled badges, double-digit scores, and 2–4 player HUD transitions reproduced offline from captured frames | [`test_observation.py#L196`](test_observation.py#L196) · [`test_driver_selection.py`](test_driver_selection.py) · [`test_multiplayer_hud.py`](test_multiplayer_hud.py) |
| **Observed live runs** | During a live `1920×1080` Windows run, slow OCR made turn evidence stale; the controller logged `permission.allowed = false`, saved the diagnostic frame, and exited `stopped_unverified` with zero swings sent | [Observed Live Run Excerpt](docs/DEMO_VERIFICATION.md#observed-live-run-excerpt) · [Live Usage Guide](docs/LIVE_USAGE.md) |

## Where to Look in the Codebase

| Engineering Area | Implementation | Automated Tests |
| --- | --- | --- |
| **1080p Alignment & Parallel OCR** | [`execution_engine.py`](execution_engine.py), [`vision_engine.py`](vision_engine.py) | [`test_putt_layout.py`](test_putt_layout.py), [`test_driver_selection.py`](test_driver_selection.py) |
| **Dynamic 2–4 Player Turn Sync** | [`multiplayer_hud.py`](multiplayer_hud.py), [`context_manager.py`](context_manager.py), [`game_state.py`](game_state.py) | [`tests/unit/test_dynamic_multiplayer.py`](tests/unit/test_dynamic_multiplayer.py), [`test_multiplayer_hud.py`](test_multiplayer_hud.py) |
| **Fail-Closed Guards & Recovery** | [`agent/round_recovery.py`](agent/round_recovery.py), [`agent/shot_pipeline.py`](agent/shot_pipeline.py), [`exceptions/cleanup.py`](exceptions/cleanup.py) | [`test_shot_pipeline.py`](test_shot_pipeline.py), [`test_caption_focus.py`](test_caption_focus.py), [`tests/unit/test_phase_zero_fixes.py`](tests/unit/test_phase_zero_fixes.py) |
| **SQLite Telemetry & Audit Replay** | [`telemetry/`](telemetry/), [`database/`](database/) | [`test_telemetry.py`](test_telemetry.py), [`test_database_transactions.py`](test_database_transactions.py) |
| **Offline Test Boundary & CI** | [`run_offline_tests.py`](run_offline_tests.py), [`scripts/recruiter_demo.py`](scripts/recruiter_demo.py), [`.github/workflows/ci.yml`](.github/workflows/ci.yml) | [`tests/unit/test_replay_isolation.py`](tests/unit/test_replay_isolation.py) |
| **Reusable Control & Vision Package** | [`src/automation_agent/`](src/automation_agent/) (Win32 structs, shot-clock overlay, motion evidence) | [`test_shot_clock.py`](test_shot_clock.py), [`tests/unit/test_phase_two_fixes.py`](tests/unit/test_phase_two_fixes.py) |

## Project Documentation

- [Engineering Case Study](docs/ENGINEERING_CASE_STUDY.md) — Deep dive into fail-closed controls, 1080p parallel OCR, dynamic multiplayer turn sync, and offline CI design
- [Offline Verification & Demo Summary](docs/DEMO_VERIFICATION.md) — Recorded test counts, sample output, and CI coverage
- [Live Controller, Calibration & Telemetry Guide](docs/LIVE_USAGE.md) — Windows setup, Solo/Multiplayer CLI flags, calibration, and Python telemetry API
- [System Architecture](SYSTEM_ARCHITECTURE.md) | [Database Schema](DATABASE_SCHEMA.md) | [Contributing](CONTRIBUTING.md) | [Roadmap](ROADMAP.md)

## Author

**James McPherson** is a cybersecurity and technology professional focused on automation, systems engineering, infrastructure, and security-minded software development.
