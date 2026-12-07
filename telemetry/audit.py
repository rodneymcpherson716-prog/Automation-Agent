"""Index shot decisions from the append-only controller event log."""

from contextlib import closing
from datetime import datetime
import json
from pathlib import Path
import sqlite3

from runtime_compat import resolve_runtime_data_path
from shot_store import DATABASE, _connect, import_captures
from telemetry.controller_events import events_from_run
from telemetry.repository import (
    append_events,
    decision_events as decision_events,
    open_readonly as open_readonly,
)


STAGES = {
    'shot_attempt_started': 'started',
    'shot_planned': 'planned',
    'shadow_recommendation': 'shadow_recommendation',
    'bunker_swing_blocked': 'blocked',
    'swing_initiated': 'swing_initiated',
    'accuracy_input_sent': 'input_sent',
    'post_shot_state_detected': 'transition_verified',
    'new_shot_capture': 'capture_recorded',
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS decision_events (
    run_id TEXT NOT NULL,
    event_line INTEGER NOT NULL CHECK (event_line > 0),
    shot_id TEXT NOT NULL,
    occurred_at TEXT NOT NULL,
    stage TEXT NOT NULL,
    details_json TEXT NOT NULL,
    PRIMARY KEY (run_id, event_line)
)
"""


def _fields(source, *keys):
    return {key: source[key] for key in keys if key in source}


def _details(event):
    details = _fields(event, 'hole', 'stroke', 'mode', 'reason', 'distance',
                      'distance_unit', 'club', 'power_pct', 'observed_power_pct',
                      'outcome', 'complete', 'missing', 'remaining_distance', 'result_attributed',
                      'retry_count', 'duration_seconds')
    state = event.get('state') or {}
    plan = event.get('plan') or {}
    if state:
        details.update(_fields(state, 'hole', 'mode', 'distance', 'lie'))
        if state.get('shot') is not None:
            details['stroke'] = state.get('shot')
        if state.get('unit') is not None:
            details['distance_unit'] = state.get('unit')
        if state.get('club_name') is not None:
            details['selected_club'] = state.get('club_name')
        details['wind'] = _fields(state.get('wind') or {}, 'low_mph', 'high_mph',
                                  'screen_dx', 'screen_dy')
    if plan:
        details.update(_fields(plan, 'objective', 'risk_level', 'expected_score', 'block_reason', 'confidence'))
        details.update(requested_power_fraction=plan.get('power'),
                       spin_advice=plan.get('spin_advice'),
                       recommended_club=plan.get('recommended_club'))
    if event.get('event') == 'shadow_recommendation':
        recommendation = (event.get('prediction') or {}).get('recommendation') or {}
        details.update(_fields(recommendation, 'abstentions'))
        details.update(_fields(recommendation.get('selected') or {}, 'club', 'power', 'source', 'confidence'))
    return details


def _index_log(connection, log):
    run_id = log.parent.name
    counts = dict(inserted=0, already_present=0, skipped=0)
    attempt = None
    may_have_sent_input = False
    with log.open(encoding='utf-8-sig', errors='replace') as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                event = json.loads(line)
                if not isinstance(event, dict):
                    raise ValueError('Expected an event object')
                name = event.get('event')
                if not isinstance(name, str):
                    raise ValueError('Expected an event name')
                stage = STAGES.get(name)
                shot_id = event.get('shot_id')
                if name == 'session_closed' and event.get('status') == 'stopped_unverified':
                    shot_id = attempt
                    stage = 'unverified' if may_have_sent_input else 'blocked'
                if stage is None or shot_id is None:
                    continue
                prefix, separator, suffix = shot_id.partition(':') if isinstance(shot_id, str) else ('', '', '')
                if not separator or prefix != run_id or not suffix:
                    raise ValueError('Shot identity must belong to this run')
                timestamp = event['time']
                if datetime.fromisoformat(timestamp).utcoffset() is None:
                    raise ValueError('Expected a timestamp with UTC offset')
                payload = json.dumps(_details(event), sort_keys=True, allow_nan=False)
            except (AttributeError, KeyError, TypeError, ValueError):
                counts['skipped'] += 1
                continue

            if stage in ('started', 'planned') and shot_id != attempt:
                attempt, may_have_sent_input = shot_id, False
            if stage in ('swing_initiated', 'input_sent'):
                attempt, may_have_sent_input = shot_id, True
            if stage in ('blocked', 'transition_verified', 'unverified') and shot_id == attempt:
                attempt, may_have_sent_input = None, False

            inserted = connection.execute(
                'INSERT INTO decision_events VALUES (?, ?, ?, ?, ?, ?) '
                'ON CONFLICT(run_id, event_line) DO NOTHING',
                (run_id, line_number, shot_id, timestamp, stage, payload),
            ).rowcount
            counts['inserted' if inserted else 'already_present'] += 1
    return counts


def index_run(database, run):
    """Index one run after its controller finishes writing the event log."""
    log = Path(run) / 'events.jsonl'
    if not log.is_file():
        raise FileNotFoundError(log)
    with closing(_connect(database)) as connection, connection:
        connection.row_factory = sqlite3.Row
        connection.execute(SCHEMA)
        connection.execute('CREATE INDEX IF NOT EXISTS decision_events_shot ON decision_events (shot_id)')
        counts = _index_log(connection, log)
        append_events(connection, events_from_run(connection, log.parent.name))
        return counts


def replay(database, runs):
    """Recover completed shots and audit events from their original files."""
    shots = import_captures(database, runs)
    events = dict(inserted=0, already_present=0, skipped=0)
    for log in sorted(Path(runs).glob('*/events.jsonl')):
        for key, count in index_run(database, log.parent).items():
            events[key] += count
    return dict(shots=shots, events=events)


def default_database():
    return resolve_runtime_data_path(Path.cwd(), DATABASE.name)
