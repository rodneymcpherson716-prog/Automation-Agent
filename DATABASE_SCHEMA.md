# Database Schema

The project includes a bundled relational database, a runtime shot index, and a shadow-learning store. The telemetry CLI reads and writes the runtime index. Replay creates missing runtime tables and recovers rows from run files.

## Runtime shot index

The default path is `runtime_data/shots.sqlite3`. The controller can use the legacy runtime directory when its database already exists. Replayed rows refer back to the source files under `automation_debug/runs/<run_id>/`.

~~~mermaid
erDiagram
    SHOTS |o..o{ DECISION_EVENTS : "linked by shot_id"
    SHOTS |o..o{ TELEMETRY_EVENTS : "linked by shot_id"
    SHOTS {
        text shot_id PK
        text run_id
        text artifact
        integer hole
        integer stroke
        text outcome
        text capture_json
    }
    DECISION_EVENTS {
        text run_id PK
        integer event_line PK
        text shot_id
        text occurred_at
        text stage
        text details_json
    }
    TELEMETRY_EVENTS {
        text event_id PK
        text event_type
        text occurred_at
        text round_id
        text shot_id
        text payload_json
    }
~~~

`shots` contains completed capture records. `outcome` is `next` or `complete` and describes the screen transition. `target_distance` carries a `target_unit` of `yd` or `ft`. Elevation uses feet, wind speed uses mph, and wind direction uses screen-vector components. The two power columns use fractions in the range 0–1. Evidence can be null when verification is unavailable. `capture_json` preserves the versioned packet, including verification flags, reported lie, remaining-distance evidence, and the fields that were missing.

`decision_events` stores offset-aware timestamps and the original line number in `events.jsonl`. A blocked attempt can have events without a corresponding `shots` row, so `shot_id` is a logical link. The combined `run_id` and `event_line` key makes replay idempotent. Preserve the original run directory names and log line order when moving the artifacts.

`telemetry_events` is append-only and stores the typed event in `payload_json`. The indexed metadata supports filtering by round and event type. `occurred_at` is normalized to UTC. Application callers can submit events directly, so `round_id` and `shot_id` serve as correlation keys and can be empty. If an event ID is seen again, the first stored payload is retained. Replay upserts the audit index and appends typed projections in one transaction per run. The same replay command backfills the typed table in an existing database.

The putt report is computed from captured putting strokes and logged swing attempts. The 5-foot band covers 4–6 ft, the 10-foot band covers 8–12 ft, and the 20-foot band covers 16–24 ft. Endpoints are inclusive. The denominator is holed plus missed, with unknown totals shown alongside it. A band with zero verified samples has a null make rate.

## Bundled database

`automation_agent.db` contains the earlier relational schema. Its integer `shots.id` belongs to that file. The runtime index uses a text identifier tied to the run and the shot attempt.

The manual-caddie repository initializes this relational schema from `database/schema.sql` and enables SQLite foreign keys on each connection. Its default database is `runtime_data/caddie.sqlite3`. The shot, result and recommendation from a confirmed manual entry share one transaction.

~~~mermaid
erDiagram
    COURSES ||--o{ HOLES : contains
    HOLES |o--o{ SHOTS : played_on
    SESSIONS ||--o{ SHOTS : records
    CLUBS |o--o{ SHOTS : uses
    WIND_CONDITIONS |o--o{ SHOTS : describes
    SHOTS ||--o{ SHOT_RESULTS : has
    SHOTS ||--o{ RECOMMENDATIONS : has
    SHOTS ||--o{ SCREENSHOTS : has
    CLUBS ||--o{ CLUB_DISTANCES : profiles
    SESSIONS ||--o{ AGENT_EVENTS : logs
    SESSIONS |o--o{ USER_STATS : summarizes
~~~

Runtime settings and calibration profiles use JSON. The proposed course knowledge layer can build on course and hole identities when verified tee layouts and hazard data are available. Putt history is currently a derived report over the runtime index.

## Shadow-learning store

The learning module opens `learning/memory.sqlite3` in the resolved calibration location. Its tables hold metadata, observations, predictions, model versions, and champions. See [the schema in code](automation_learning.py#L155-L173).

## Replay and export

~~~powershell
python -m telemetry replay --runs automation_debug/runs
python -m telemetry audit --format csv
python -m telemetry putts --run-id '20261128_140000_abcdef12'
python -m telemetry events --event-type execution --format csv
python -m telemetry summary
~~~

Use `--database` before the subcommand to select a specific file. All report commands open the selected database read-only. Older captures can still appear in shot and putt reports. Audit replay requires shot IDs on the relevant event lines.
