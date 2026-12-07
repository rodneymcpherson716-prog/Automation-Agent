# System Architecture

Automation Agent reads an on-screen golf HUD and attempts a stroke only when it has current evidence for the turn, club, target, and swing controls. The offline telemetry tools replay saved evidence with the Python standard library.

| Component | Responsibility |
| --- | --- |
| [execution_engine.py](execution_engine.py) | Orchestrates capture, planning, Windows input, and post-shot verification. |
| [vision_engine.py](vision_engine.py) | Reads HUD and meter evidence, applies calibration, and owns the run log. |
| [context_manager.py](context_manager.py) and [game_state.py](game_state.py) | Check format, ownership, turn readiness, time budget, and measured conditions. |
| [automation_core.py](automation_core.py) and [terrain_handler.py](terrain_handler.py) | Provide baseline power calculations and terrain-specific rules. |
| [round_manager.py](round_manager.py) | Verifies hole transitions and scopes artifacts for multi-hole runs. |
| [shot_capture.py](shot_capture.py) and [shot_store.py](shot_store.py) | Preserve before-and-after evidence and persist verified captures. |
| [telemetry](telemetry/) | Records typed observations, replays controller logs into SQLite, and exports audit and tuning reports. |
| [automation_learning.py](automation_learning.py) | Stores observations and produces shadow recommendations for review. |

The controller uses MSS, NumPy, OpenCV, Tesseract OCR, and Windows input APIs. The `agent/` package owns the decision timing and the verified swing handoff. The `vision/` package applies reviewed screen regions and provides passive calibration tools. The [README](README.md) includes offline and Windows setup.

## Decision flow

1. Capture the target window and read the current HUD.
2. Verify the turn, stroke identity, distances, and meter readiness. Reread within the available time when the HUD is settling.
3. Select a usable club and calculate power and spin advice. A provisional bunker plan can be recorded with execution blocked.
4. Recheck the turn and measurements immediately before the swing. Record that the swing phase started, then execute drag, release, and timing input.
5. Verify the result through motion and a stable next-stroke HUD or completion screen. Save the evidence and record any missing fields.
6. Index the linked decision events at session close. The log records the attempt even when post-shot verification stops before a capture can be assembled.

~~~mermaid
flowchart TD
    Start[Capture and verify state] --> Plan[Plan shot]
    Start -->|Verification stops| Blocked[Blocked]
    Plan --> Guard[Check turn and measurements again]
    Guard -->|Check fails| Blocked
    Guard -->|Check passes| Swing[Swing phase starts]
    Swing --> Verify[Verify screen transition]
    Verify -->|Evidence insufficient| Unknown[Unverified outcome]
    Verify -->|Evidence sufficient| Capture[Save shot capture]
    Blocked --> Log[Append run events]
    Unknown --> Log
    Capture --> Log
    Log --> Close[Index SQLite at session close]
~~~

## Error handling and recovery

- F9 and focus or geometry checks can stop the controller during live execution. A stroke may have been consumed once release begins, so an interrupted swing stops the run. The next run reacquires current state.
- During a completion run, an observation with no verified progress is marked `STUCK` after the caller's timeout, capped at 10 seconds. The controller refreshes vision up to three times, restarts observation without replaying input, then marks the state unresolved if another 15 seconds pass without progress. State detection logs `TARGET_UNAVAILABLE` and returns `None`; the round loop starts one fresh detection cycle, then stops clearly without input if state remains unresolved. Persistent capture loss and focus loss stop after 180 seconds. Unknown or stale state never authorizes a fallback stroke.
- A shot attempt starts after the controller's turn wait. Earlier stops appear in the run log. A stop during an attempt before the swing phase is recorded as `blocked`. A stop after that phase begins is recorded as `unverified` until the transition has been verified. Confirmed input is logged separately.
- Session events and shot artifacts are written before their audit index. If SQLite is locked or unavailable, the original files can be replayed. A log cut short by a crash can still contribute complete event lines and captures.
- The 60-second alternate-shot clock is a turn budget. Outcome verification has its own timeout after input. [Clock details](AUTOMATION_PRACTICE_CLOCK.md)

~~~mermaid
flowchart TD
    Start[Starting] --> Analyze[Analyze screen]
    Analyze -->|Fresh verified state| Verify[Verify turn and controls]
    Analyze -->|Vision lost| Vision[Reopen capture and refresh view]
    Analyze -->|Focus lost during completion run| Focus[Restore verified game window]
    Analyze -->|Focus lost outside completion run| Stop[Stop without input]
    Vision --> Analyze
    Focus --> Analyze
    Verify -->|Checks pass| Continue[Continue current step]
    Verify -->|Unknown, stale, or conflicting| Analyze
    Analyze -->|Recovery exceeds 180 seconds| Stop
~~~

## Putting evidence

A holed putt requires repeated `HOLED OUT` evidence after shot motion in a verified solo turn. A miss requires motion and a verified one-stroke advance on the same hole, with attribution from the solo HUD or the shot result checks. Break and miss direction use the tracked ball and cup from a reviewed fixed-camera view. The reader runs after the stroke and does not supply aim or power settings.

### Putt evidence calibration

Use a reviewed ready-putt screenshot from the live window. Resize it to the same 644×364 frame size used by the observer. Crop two distinct grayscale templates around the visible ball and cup, and save them as `calibration/putt_ball.png` and `calibration/putt_cup.png`. Choose a textured background rectangle that stays static and a green rectangle that contains the ball path and cup.

Save `calibration/putt_evidence.json` with the original window width and height and the two rectangles in the resized image. Each rectangle uses `[x, y, width, height]`. These values illustrate the file format and need to be measured from the reviewed screenshot.

~~~json
{
  "schema": 1,
  "source_size": [1288, 728],
  "background": [100, 70, 95, 40],
  "green": [150, 120, 350, 215]
}
~~~

The reader checks the background and cup position across the sampled frames and requires unique ball matches. Break is the measured change in the visible trajectory angle in screen space. A miss direction also requires five settled samples and a verified solo stroke advance. A camera change, ambiguous marker, or missing profile leaves the fields empty. Review controlled live captures to validate each local profile before relying on its readings.

## Telemetry API

`TelemetryRecorder` exposes `record_shot`, `record_putt`, `record_decision`, and `record_execution`. `SQLiteTelemetryRecorder` accepts an injected `TelemetryRepository` or a database path and delegates writes to the matching `insert_*` method. Each write returns whether it stored a new event. The event models, recorder, analytics, and exporters use the Python standard library.

`get_round_shots` and `get_round_putts` return typed observations in chronological order. `get_recent_shots` returns up to 100 observations by default, newest first. `get_recent_failures` returns executions explicitly marked as failed, newest first. The queries use read-only connections.

### Performance metrics

`TelemetryAnalytics` uses the latest recorded observation per shot or putt. Approach and bunker accuracy measure average yards left to the pin. Wind adjustment accuracy measures the same distance for shots explicitly marked `wind_adjusted`. Putting accuracy is the percentage made among putts with verified results. Execution timing uses one measurement per shot and falls back to a linked completed execution when the shot has no recorded duration.

`PerformanceMetrics` counts round IDs with recorded play, including partial rounds. It uses recorded final round scores and reported hole putt counts for scoring averages. Fairway accuracy uses known outcomes from eligible tee shots. Recommendation success uses verified outcomes for shots explicitly marked as following the recommendation. Unknown observations stay out of the averages, and an average with no eligible data is `None`.

`TelemetryExporter` writes all events to CSV or JSON. `export_round` filters by round ID and takes its format from the `.csv` or `.json` extension. CSV retains the type-specific fields in a JSON payload column.

| Event | Measurements |
| --- | --- |
| `ShotTelemetry` | Starting distance in yards, remaining distance in feet, wind speed in mph, heading in degrees clockwise from screen-up, and measured power on a 0–100 scale. Shot success requires an explicit result. |
| `PuttTelemetry` | Starting and remaining distance in feet, optional break angle in degrees, planned and observed power on a 0–100 scale, and a verified outcome or miss direction when available. |
| `DecisionTelemetry` | Recommendation type, input and recommendation dictionaries compatible with JSON, and optional confidence on a 0–1 scale. |
| `ExecutionTelemetry` | Action, measured duration in seconds, completion status, retry count, and error text when present. |

At session close or during offline replay, the controller adapter maps existing log stages and captures to typed events. It uses the run directory name as `round_id` and the logged attempt identity as `shot_id`. It derives stable event IDs from the source identity and uses the recorded time. A capture without a timestamped audit entry remains available through the original shot index and putt report.

The typed events distinguish an attempted swing, completed input, and verified result. The controller records spin advice in decisions. The shot event’s applied spin stays empty until it can be measured. The CLI summary counts every decision and uses the latest measurement per shot or putt when calculating outcome rates.
