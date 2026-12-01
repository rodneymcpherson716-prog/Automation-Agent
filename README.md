# Automation Agent

**Production-oriented Python automation, computer vision, and reliability engineering**

Automation Agent is a supervised Windows desktop automation system that observes application state, validates turn and shot evidence, recommends a club and power plan, and can execute a guarded golf stroke. It also preserves telemetry and evidence for review after each attempt.

The project demonstrates a controlled automation architecture with:

- Screen capture and OCR-based state detection
- Turn, window, focus, geometry, and emergency-stop guards
- Bunker, short-game, putting, and shot-pipeline decision logic
- Verified result capture and unknown/unverified outcome handling
- SQLite and JSON telemetry with replay, audit, analytics, and export
- Offline regression tests that block real capture and native input
- A migration path from historical monolithic scripts to named packages

> This is a supervised research and engineering project, not an unattended game bot. Live input remains explicit and user-controlled.

## Engineering highlights

| Area | Implementation |
| --- | --- |
| Safety and control flow | Foreground/window checks, F9 emergency stop, pre-input verification, and explicit blocked/unverified states |
| Computer vision | MSS capture, OpenCV processing, Tesseract OCR, calibrated regions, and putt trajectory evidence |
| Application state | Turn ownership, format detection, readiness checks, shot clock handling, and result verification |
| Decisioning | Club recommendations, wind and elevation adjustments, spin advice, bunker logic, and shadow learning |
| Persistence | SQLite repositories, relational services, shot artifacts, replayable session logs, and idempotent telemetry |
| Reliability | Synthetic fixtures, native-I/O guards, transaction tests, replay tests, and offline discovery |

## Repository layout

```text
agent/                 Shot-pipeline orchestration
caddie/                Club and shot recommendation logic
database/              SQLAlchemy models, repositories, services, and schema
telemetry/             Typed events, SQLite storage, replay, analytics, exports
vision/                Image/OCR readers and calibration tools
exceptions/            Repository and domain error definitions
fixtures/              Synthetic, replayable test evidence
tests                  test_*.py modules at the repository root
execution_engine.py    Live Windows controller entry point
main.py                Manual caddie entry point
run_offline_tests.py   Offline suite runner with native I/O blocked
legacy/                Historical versioned scripts retained for reference
archive/               Explicit historical backups and repair snapshots
docs                   Architecture and operational guides at repository root
```

## Quick start: offline telemetry

Python 3.11 or later is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

$demoDb = Join-Path $env:TEMP ("automation-agent-demo-" + [guid]::NewGuid() + ".sqlite3")
python -m telemetry --database $demoDb replay --runs fixtures/telemetry_demo
python -m telemetry --database $demoDb summary
python -m telemetry --database $demoDb putts
python -m telemetry --database $demoDb audit --run-id demo-blocked
python -m telemetry --database $demoDb events --event-type decision --format csv
```

Run the guarded controller regressions:

```powershell
.\.venv\Scripts\python.exe -B run_offline_tests.py
```

The offline runner patches MSS capture and Windows input APIs. Any attempt to reach real capture or native input fails the test and is reported as a blocked attempt.

## Manual caddie

```powershell
.\.venv\Scripts\python.exe -m main
.\.venv\Scripts\python.exe -m main --image path\to\screenshot.png
.\.venv\Scripts\python.exe -m main --capture
```

Recording a played shot is optional and requires an explicit confirmation.

## Live Windows controller

Install the controller dependencies and Tesseract OCR:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\start_agent.cmd --check
```

With the target application visible and brought to the foreground:

```powershell
.\start_agent.cmd --observe
.\start_agent.cmd --solo-confirmed --timeout 120
.\start_agent.cmd
```

`F9` is the emergency stop. Live execution also stops on focus loss, window movement or resize, an unverified turn, or a missing/ambiguous calibration. Never use the controller unattended.

See [AUTOMATION_CONTROLLED_TEST.md](AUTOMATION_CONTROLLED_TEST.md) for the current guarded testing procedure.

## Architecture

```mermaid
flowchart LR
    Capture[Screen capture] --> Observe[HUD and meter observation]
    Observe --> Verify[Turn and readiness verification]
    Verify --> Plan[Club and power planning]
    Plan --> Guard[Pre-input safety checks]
    Guard --> Execute[Windows input]
    Execute --> Evidence[Result verification]
    Verify --> Audit[Decision telemetry]
    Plan --> Audit
    Guard --> Audit
    Evidence --> Audit
    Audit --> Storage[SQLite and export]
```

Detailed design, recovery behavior, telemetry contracts, and evidence rules are documented in [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md).

## Testing

```powershell
python -B -m unittest -v test_telemetry
python -B run_offline_tests.py test_shot_pipeline test_calibration_profiles test_shot_capture
python -B run_offline_tests.py
```

`requirements-dev.txt` adds coverage tooling:

```powershell
python -m pip install -r requirements-dev.txt
python -m coverage run run_offline_tests.py
python -m coverage report
```

Tests cover transaction rollback, replay idempotence, unknown outcomes, calibration fallback, shot-capture attribution, putt evidence, and the native-I/O boundary.

## Documentation

- [System architecture](SYSTEM_ARCHITECTURE.md)
- [Database schema](DATABASE_SCHEMA.md)
- [Repository audit](REPOSITORY_AUDIT.md)
- [Migration plan](MIGRATION_PLAN.md)
- [Contributing](CONTRIBUTING.md)
- [Roadmap](ROADMAP.md)
- [Controlled test procedure](AUTOMATION_CONTROLLED_TEST.md)

## Professional context

This repository is suitable for review as a software engineering and cybersecurity-adjacent portfolio project: it emphasizes least-privilege operation, explicit safety boundaries, fail-closed verification, auditability, data integrity, and reproducible testing.

## Author

**James McPherson** - software engineering, cybersecurity, infrastructure, automation, and systems reliability.
