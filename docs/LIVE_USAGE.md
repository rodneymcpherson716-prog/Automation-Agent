# Live Controller, Calibration & Telemetry API Guide

This guide covers local Windows setup, live Solo and Multiplayer execution modes, manual stroke calibration, and direct Python telemetry usage. For the 60-second offline verification workflow, see [README.md](../README.md) and [DEMO_VERIFICATION.md](DEMO_VERIFICATION.md).

## Local Environment Setup (Windows)

Requires Python 3.11+ and Tesseract OCR installed locally:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\start_agent.cmd --check
```

Display and player settings live in [`config.py`](../config.py) (`AUTOMATION_PLAYER`, `AUTOMATION_DISPLAY_WIDTH`, `AUTOMATION_DISPLAY_HEIGHT`, `AUTOMATION_DISPLAY_MONITOR`, `AUTOMATION_DISPLAY_FULLSCREEN`), defaulting to `1920 x 1080` on monitor 2 across both maximized windowed and borderless fullscreen layouts (with automatic title-bar crop normalization, native screen-space meter tracking, and proportional 16:9 scaling for windowed layouts such as `1288 x 728`).

## Live Execution Commands

- **Read-only HUD inspection (no input sent):**
  ```powershell
  .\start_agent.cmd --observe
  ```
  Add `--solo-confirmed` to run the fresh read-only Solo turn check against the foreground target window.

- **Fresh 9-hole Solo round (hole 1, stroke 1):**
  ```powershell
  .\start_agent.cmd 9
  ```

- **Resume a Solo round mid-round (or from an open hole-intro screen):**
  ```powershell
  .\start_agent.cmd --holes 4 --solo-confirmed --activate
  ```

- **Live 2-to-4 player Multiplayer match:**
  Uses `DynamicMultiplayerHudReader` for live turn detection, `:SS` shot-clock reading, watching-banner vetoing, fast-path opponent polling, and focus recovery during multi-hole rounds. Optional `--multiplayer-format {STROKE_PLAY,MATCH_PLAY,SKINS}`:
  ```powershell
  .\start_agent.cmd --multiplayer --players 4 --holes 9 --activate
  ```

Both multi-hole Solo and Multiplayer modes bring the target window forward, display a non-focus-stealing 90-second visual shot-clock overlay on monitor 1 (`src/automation_agent/control/shot_clock_overlay.py`), and enforce fail-closed readiness and `F9` emergency-stop monitoring. Pass `--practice-shot-clock 60` or `90` in Solo mode to enforce a strict simulated shot clock.

## Manual Stroke Calibration

If `--check` reports a missing stroke recording, run the recorder, focus the target window, and perform one manual stroke with its accuracy click (use `--timeout 120` for a longer focus window):

```powershell
.\.venv\Scripts\python.exe -m vision.calibration.stroke
```

## Offline Telemetry CLI & Python API

Replay synthetic fixtures into a temporary SQLite database and inspect decisions:

```powershell
$demoDb = Join-Path $env:TEMP ("automation-agent-demo-" + [guid]::NewGuid() + ".sqlite3")
python -m telemetry --database $demoDb replay --runs fixtures/telemetry_demo
python -m telemetry --database $demoDb audit --run-id demo-blocked
python -m telemetry --database $demoDb putts
python -m telemetry --database $demoDb events --event-type decision --format csv
python -m telemetry --database $demoDb summary
python -B -m unittest -v test_telemetry
```

Record and analyze telemetry directly from Python:

```python
from telemetry import (
    DecisionTelemetry,
    SQLiteTelemetryRecorder,
    TelemetryAnalytics,
    TelemetryExporter,
    TelemetryRepository,
)

repository = TelemetryRepository("demo_telemetry.sqlite3")
recorder = SQLiteTelemetryRecorder(repository)
recorder.record_decision(
    DecisionTelemetry(
        decision_id="decision-001",
        round_id="round-001",
        shot_id="shot-001",
        recommendation_type="shot_plan",
        inputs={"distance_yards": 162.3, "lie": "fairway"},
        recommendation={"club": "7I", "power_pct": 94.5, "spin": "backspin"},
    )
)

analytics = TelemetryAnalytics(repository)
metrics = analytics.performance_metrics()
exporter = TelemetryExporter(repository)
exporter.export_csv("exports/telemetry.csv")
exporter.export_round("round-001", "exports/round-001.json")
```

Run the full local offline test runner (blocking Win32 input and MSS capture at the boundary):

```powershell
$env:AUTOMATION_DISABLE_LOCAL_DEBUG_FIXTURES='1'
.\.venv\Scripts\python.exe -B run_offline_tests.py
```

See also [AUTOMATION_CONTROLLED_TEST.md](../AUTOMATION_CONTROLLED_TEST.md), [AUTOMATION_PRACTICE_CLOCK.md](../AUTOMATION_PRACTICE_CLOCK.md), and [SYSTEM_ARCHITECTURE.md](../SYSTEM_ARCHITECTURE.md).
