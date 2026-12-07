# Engineering Case Study: Automation Agent

**Author:** James McPherson  
**Domain:** Computer Vision Automation, Fail-Closed Systems Engineering, Observability & Testing  
**Stack:** Python 3.11–3.13, OpenCV, Tesseract OCR, MSS, Win32 `SendInput`, SQLite, GitHub Actions CI

---

## Executive Summary

Desktop UI automation is notoriously brittle: fixed-pixel scripts break across resolutions, transient rendering glitches trigger wrong inputs, and testing usually requires a live GUI. **Automation Agent** solves these problems by treating desktop automation like a **safety-critical control loop**—separating perception, state verification, planning, execution, and post-run auditing behind explicit fail-closed boundaries.

The result is a modular Python framework that runs live on Windows (`1288×728` windowed through `1920×1080` maximized/fullscreen) while remaining **100% verifiable offline on Linux/macOS/Windows** via deterministic replay and 181 automated tests with zero native OS input.

---

## 1. Fail-Closed Control & Safety Boundaries

### Problem
In real-time desktop automation, false positives are far worse than waiting: a misread HUD label, a brief focus steal, an outdated screenshot, or a held mouse button can corrupt application state immediately.

### Architecture & Solution
- **Strict verification before every action (`game_state.py`, `context_manager.py`):** Execution is denied by default unless all invariants pass simultaneously:
  - **Two-frame stability:** Turn ownership and state signatures must agree across two distinct captured frames.
  - **Freshness budget (`<= 4s`):** Every turn-permission check computes exact monotonic age (`perf_counter`) from pixel capture; stale OCR readings are rejected automatically.
  - **Explicit control verification:** Both the visual ready trigger and meter geometry must be independently detected in the same frame.
- **Unconditional input cleanup (`execution_engine.py`, `exceptions/cleanup.py`):** A dedicated background monitor thread (`Safety`) polls foreground focus, window geometry, and the `F9` emergency stop every 5 ms. Mouse-up release is enforced inside `preserve_failure` context guards using dual native release paths and verified against Windows button state.
- **Bounded recovery without duplicate actions (`agent/round_recovery.py`):** On focus loss or blank capture, the controller refreshes the verified native window caption up to three times and re-acquires state without ever blindly retrying a consumed action.

---

## 2. Multi-Resolution (`1920×1080`) HUD Alignment & Parallel OCR Pipeline

### Problem
Scaling a computer-vision pipeline from a `1288×728` reference window to a maximized `1920×1080` monitor exposed two compounding bottlenecks:
1. **Non-proportional OS chrome drift:** Windows title bars have a fixed `31 px` height (`4.26%` of `728 px`, but only `2.87%` of `1080 px`). Every fractional HUD crop shifted upward by `~1.4%`, causing primary OCR reads to miss and triggering cascading fallback passes.
2. **Sequential OCR latency:** Spawning `tesseract.exe` sequentially across multiple HUD regions and thresholding variants pushed single-frame observation time past **40+ seconds**, exceeding real-time shot-clock budgets.

### Architecture & Solution
- **Separated OCR normalization vs. native control space (`execution_engine.py`):**
  - High-resolution maximized frames receive virtual chrome padding **only on an internal OCR view** normalized to the calibrated `1288×728` reference scale.
  - Native screen coordinates for meter tracking, mouse drags, and click anchors remain completely unpadded—eliminating pixel offset drift during live execution.
- **Two-tier parallel OCR execution:**
  - Configured `OMP_THREAD_LIMIT=1` to eliminate OpenMP thread-pool contention across concurrent short Tesseract calls on Windows.
  - Introduced a thread-safe `OCR_CACHE` plus two-tier `ThreadPoolExecutor` workers (`_BRANCH_POOL` for independent HUD regions and `_OCR_POOL` for threshold/PSM variants), propagating `contextvars` telemetry capture cleanly across threads.
  - Added short-circuit consensus checks and skipped non-applicable green-speed fallbacks outside putting mode.
- **Impact:** Cut multi-region frame extraction dramatically while restoring exact field accuracy across `1920×1080` tee shots and green putts (`readiness_problems: []`).

---

## 3. Dynamic 2-to-4 Player Turn Arbitration Without Hardcoded Templates

### Problem
Static pixel-template matching breaks whenever player rosters, opponent usernames, or team colors change between sessions (e.g., black usernames in 2-player matches vs. green/gold team usernames in 4-player matches).

### Architecture & Solution
- **Dynamic row segmentation (`multiplayer_hud.py:DynamicMultiplayerHudReader`):**
  - Uses HSV saturation/value band analysis to locate the single bright active row and count 1–3 compact dark slate inactive rows (`2–4` players total) without pre-registered opponent templates.
  - Extracts team-colored usernames reliably via a minimum-RGB-channel fallback (`nm_crop.min(axis=2)`), turning green, gold, and black text into high-contrast dark glyphs on white.
  - Runs active-name OCR, top-center watching-banner detection (`WATCHING OPPONENT` / `WATCHING TEAMMATE`), shot-clock reading (`:SS`), and ready-control checks concurrently with an exact-frame SHA-256 single-entry cache to avoid redundant OCR on identical frames.
- **Monotonic shot-clock & fast-path polling (`context_manager.py`):**
  - During opponent turns, the wait loop runs lightweight HUD-only polling instead of full shot-state OCR, keeping CPU usage low and reacting immediately on turn handoff.
  - Resets `turn_deadline` deterministically on player transitions while rejecting non-monotonic timer jumps.

---

## 4. Deterministic Offline Testing, Telemetry & CI

### Problem
Automated UI projects are difficult for reviewers and CI pipelines to trust when tests depend on a live target window or external debug dumps.

### Architecture & Solution
- **Hard-blocked native boundaries (`run_offline_tests.py`):** Patches Win32 input APIs (`SendInput`, `mouse_event`, `keybd_event`, `SetCursorPos`, `SetForegroundWindow`, `ShowWindowAsync`, `SystemParametersInfoW`) and `mss.grab` to raise immediately if any test attempts real OS input or screen capture—reporting `Native input / real capture attempts: 0`.
- **SQLite telemetry & replay (`telemetry/`, `database/`):** Structured `DecisionTelemetry`, `ShotTelemetry`, `PuttTelemetry`, and `ExecutionTelemetry` records use atomic SQLite transactions and idempotent replay so any run can be audited or exported to CSV/JSON after the fact.
- **60-second reviewer verification (`scripts/recruiter_demo.py`, `.github/workflows/ci.yml`):**
  - `--stdlib-only`: Zero-install Python standard library demo + 21 unit tests (~4s).
  - `--full`: Full 19-suite CI regression pack (**181 tests**, ~40s).
  - Automated GitHub Actions CI runs across **Python 3.11, 3.12, and 3.13** on Ubuntu Linux alongside `ruff` linting, `bandit` static security scanning, and `pip-audit` dependency auditing.

---

## Key Takeaways for Technical Interviews

- **Systems discipline over fragile scripting:** Every action is gated by verifiable state invariants, freshness budgets, and unconditional cleanup guards.
- **Performance engineering grounded in profiling:** Diagnosed root causes (OS chrome ratio mismatch + OpenMP subprocess contention) with instrumented timing before refactoring into parallel worker pools.
- **Production-grade testability:** Designed clear seams between Win32/MSS I/O and pure state/planning logic so the entire verification suite runs deterministically in headless Linux CI.
