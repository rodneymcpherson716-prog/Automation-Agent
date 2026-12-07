# Offline Verification & Demo Summary

Reviewers and hiring managers do **not** need the target application, a Windows desktop, or Tesseract OCR installed to verify that Automation Agent works as designed. Everything below runs deterministically offline with native OS input and live screen capture hard-blocked at the boundary.

## Quick Verification Options

### Option A — Zero-Install Check (Python 3.11+ stdlib only, ~10 seconds)

Run the built-in telemetry replay, safety-guard audit, putt analytics, and SQLite transaction tests with no `pip install` required:

```powershell
python scripts/recruiter_demo.py --stdlib-only
```

### Option B — Full CI Offline Regression Suite (~40 seconds)

Install dependencies from `requirements.txt` and run the full deterministic offline suite (19 test modules covering shot planning, state detection, multiplayer turn arbitration, focus recovery, telemetry, and safety guards):

```powershell
python -m pip install -r requirements.txt
python scripts/recruiter_demo.py --full
```

`run_offline_tests.py` intercepts Win32 input APIs (`SendInput`, `mouse_event`, `keybd_event`, `SetCursorPos`, `SetForegroundWindow`, `ShowWindowAsync`, `SystemParametersInfoW`) and `mss` screen capture so any accidental native action fails the suite immediately.

## Verified Run Summary

Recorded from `python scripts/recruiter_demo.py --full`:

| Stage | Scope | Result |
| --- | --- | --- |
| **1. Telemetry Replay & Audit** | `fixtures/telemetry_demo` → temporary SQLite DB | **PASS** — 2 shot captures, 18 audit events replayed cleanly |
| **2. Zero-Dependency Unit Tests** | `test_telemetry`, `test_database_transactions` | **PASS** — 21/21 tests (`OK`) |
| **3. Full CI Offline Suite** | 19 regression suites (including `tests.unit.test_dynamic_multiplayer`) | **PASS** — 181/181 tests (`OK`), `Native input / real capture attempts: 0` |

### Sample Verification Output

```text
=== 1. Offline Telemetry Replay & Safety Audit (Python stdlib only) ===
Replayed fixtures/telemetry_demo -> 2 shot captures, 18 audit events
Fail-closed safety guard verified -> "Automatic bunker swing requires calibration"
Putt analytics bands -> 5 ft make rate: 100% (n=1), 10 ft make rate: 0% (n=1), 20 ft unknown: 1

=== 2. Zero-Dependency Core Unit Tests (Telemetry + SQLite Transactions) ===
Ran 21 tests in 7.149s — OK

=== 3. Full CI Offline Regression Suite (Native Input & Screen Capture Blocked) ===
Ran 181 tests in 40.510s — OK
Native input / real capture attempts: 0
PASS: All offline demos and CI regression suites verified with 0 native input attempts.
```

## What Each Suite Proves

- **Fail-closed safety & input boundaries (`test_shot_pipeline`, `test_caption_focus`, `test_shot_clock`):** Verifies uncalibrated lies, stale frames, focus loss, and expired turn budgets always block input before any stroke is sent.
- **Multiplayer turn & roster arbitration (`test_multiplayer_hud`, `tests.unit.test_dynamic_multiplayer`):** Verifies 2-to-4 player live HUD parsing, opponent-turn waiting, watching-banner vetoing, and shot-clock monotonicity.
- **State planning & telemetry integrity (`test_telemetry`, `test_database_transactions`, `test_shot_capture`, `test_game_intelligence`):** Verifies atomic SQLite transactions, idempotent replay, hazard-aware shot ranking, and putt distance-band analytics.
- **Continuous Integration (`.github/workflows/ci.yml`):** Automatically byte-compiles active modules, runs all 19 offline test suites with coverage across Python **3.11, 3.12, and 3.13**, and checks code quality & security with `ruff`, `bandit`, and `pip-audit`.

## Optional: Adding a Live Demo Video

If you also want to showcase live screen-capture runs alongside this offline verification pack, record a short 30–60 second clip (for example with Windows Game Bar `Win+Alt+R` or OBS) covering:

1. **Startup & Safety Checks:** Running `.\start_agent.cmd --check` and launching a run with the monitor 1 shot-clock overlay visible.
2. **Autonomous Execution:** One full tee-to-green hole (or live multiplayer turn handoff) showing HUD reading, meter drag, accuracy release, and automatic hole transition.
3. **Post-Run Audit:** Running `python -m telemetry summary` against the recorded run to show the structured audit trail.

Link the clip (or upload an MP4/GIF under `docs/`) directly from the top section of [README.md](../README.md).
