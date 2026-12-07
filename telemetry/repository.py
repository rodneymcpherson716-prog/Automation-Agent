"""SQLite persistence for telemetry events and audit queries."""

from collections.abc import Iterable
from contextlib import closing
import json
from os import PathLike
from pathlib import Path
import sqlite3
from typing import cast

from telemetry.events import TelemetryEvent
from telemetry.models import (DecisionTelemetry, ExecutionTelemetry, PuttTelemetry, ShotTelemetry,
                              event_document, event_from_document)


SCHEMA = """
CREATE TABLE IF NOT EXISTS telemetry_events (
    event_id TEXT PRIMARY KEY NOT NULL,
    event_type TEXT NOT NULL,
    occurred_at TEXT NOT NULL,
    round_id TEXT,
    shot_id TEXT,
    payload_json TEXT NOT NULL
)
"""


def open_readonly(database):
    if str(database) == ':memory:':
        connection = sqlite3.connect(':memory:', timeout=5.0)
    else:
        connection = sqlite3.connect(Path(database).resolve().as_uri() + '?mode=ro', uri=True, timeout=5.0)
    connection.row_factory = sqlite3.Row
    return connection


def has_table(connection, name):
    return connection.execute(
        "SELECT 1 FROM sqlite_schema WHERE type = 'table' AND name = ?", (name,)
    ).fetchone() is not None


def append_events(connection, events: Iterable[TelemetryEvent]) -> int:
    """Use the caller's transaction to persist an append-only batch."""
    connection.execute(SCHEMA)
    connection.execute(
        'CREATE INDEX IF NOT EXISTS telemetry_events_round_type '
        'ON telemetry_events (round_id, event_type, occurred_at, event_id)'
    )
    connection.execute(
        'CREATE INDEX IF NOT EXISTS telemetry_events_type_time '
        'ON telemetry_events (event_type, occurred_at, event_id)'
    )
    connection.execute(
        'CREATE INDEX IF NOT EXISTS telemetry_events_time '
        'ON telemetry_events (occurred_at, event_id)'
    )
    connection.execute(
        'CREATE INDEX IF NOT EXISTS telemetry_events_shot '
        'ON telemetry_events (shot_id)'
    )

    def rows():
        for event in events:
            document = event_document(event)
            yield (event.event_id, event.event_type, document['timestamp'], event.round_id,
                   event.shot_id, json.dumps(document, allow_nan=False, sort_keys=True))

    return connection.executemany(
        'INSERT INTO telemetry_events (event_id, event_type, occurred_at, round_id, shot_id, payload_json) '
        'VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(event_id) DO NOTHING',
        rows(),
    ).rowcount


def read_events(connection, *, round_id=None, event_type=None, newest_first=False,
                limit=None, failures_only=False) -> list[TelemetryEvent]:
    if not has_table(connection, 'telemetry_events'):
        return []
    query = 'SELECT payload_json FROM telemetry_events'
    filters, values = [], []
    if round_id is not None:
        filters.append('round_id = ?')
        values.append(round_id)
    if event_type is not None:
        filters.append('event_type = ?')
        values.append(event_type)
    if failures_only:
        filters.append("json_type(payload_json, '$.completed') = 'false'")
    if filters:
        query += ' WHERE ' + ' AND '.join(filters)  # nosec B608
    order = 'occurred_at DESC, event_id DESC' if newest_first else 'occurred_at, event_id'
    query += ' ORDER BY ' + order  # nosec B608
    if limit is not None:
        query += ' LIMIT ?'
        values.append(limit)
    return [event_from_document(json.loads(payload)) for (payload,) in connection.execute(query, values)]  # nosec B608


def decision_events(connection, run_id=None):
    if not has_table(connection, 'decision_events'):
        return []
    if run_id is not None:
        rows = connection.execute(
            'SELECT * FROM decision_events WHERE run_id = ? ORDER BY run_id, event_line',
            (run_id,),
        )
    else:
        rows = connection.execute('SELECT * FROM decision_events ORDER BY run_id, event_line')
    events = []
    for row in rows:
        event = dict(row)
        event['details'] = json.loads(event.pop('details_json'))
        events.append(event)
    return events


class TelemetryRepository:
    def __init__(self, database: str | PathLike[str]):
        self.database = Path(database)

    def append(self, event: TelemetryEvent) -> bool:
        return self.append_many((event,)) == 1

    def append_many(self, events: Iterable[TelemetryEvent]) -> int:
        self.database.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.database, timeout=5.0)) as connection:
            connection.execute('PRAGMA journal_mode = WAL')
            with connection:
                return append_events(connection, events)

    def _insert(self, event, expected) -> bool:
        if not isinstance(event, expected):
            raise TypeError(f'Expected {expected.__name__}')
        return self.append(event)

    def insert_shot(self, shot: ShotTelemetry) -> bool:
        return self._insert(shot, ShotTelemetry)

    def insert_putt(self, putt: PuttTelemetry) -> bool:
        return self._insert(putt, PuttTelemetry)

    def insert_decision(self, decision: DecisionTelemetry) -> bool:
        return self._insert(decision, DecisionTelemetry)

    def insert_execution(self, execution: ExecutionTelemetry) -> bool:
        return self._insert(execution, ExecutionTelemetry)

    def list_events(self, *, round_id: str | None = None,
                    event_type: str | None = None, missing_ok: bool = False) -> list[TelemetryEvent]:
        return self._read(round_id=round_id, event_type=event_type, missing_ok=missing_ok)

    def get_round_shots(self, round_id: str) -> list[ShotTelemetry]:
        """Return the round's shot observations in chronological order."""
        return cast(list[ShotTelemetry], self._read_round(round_id, 'shot'))

    def get_round_putts(self, round_id: str) -> list[PuttTelemetry]:
        """Return the round's putting observations in chronological order."""
        return cast(list[PuttTelemetry], self._read_round(round_id, 'putt'))

    def _read_round(self, round_id: str, event_type: str) -> list[TelemetryEvent]:
        if not isinstance(round_id, str) or not round_id.strip():
            raise ValueError('round_id must be a nonempty string')
        return self._read(round_id=round_id, event_type=event_type, missing_ok=True)

    def get_recent_shots(self, limit: int = 100) -> list[ShotTelemetry]:
        """Return up to limit shot observations, newest first."""
        if type(limit) is not int or limit < 0:
            raise ValueError('limit must be a nonnegative integer')
        return cast(list[ShotTelemetry], self._read(event_type='shot', newest_first=True,
                                                    limit=limit, missing_ok=True))

    def get_recent_failures(self, limit: int | None = None) -> list[ExecutionTelemetry]:
        """Return explicitly failed executions, newest first."""
        if limit is not None and (type(limit) is not int or limit < 0):
            raise ValueError('limit must be a nonnegative integer')
        return cast(list[ExecutionTelemetry], self._read(event_type='execution', newest_first=True,
                                                         limit=limit, failures_only=True, missing_ok=True))

    def _read(self, *, missing_ok=False, **filters) -> list[TelemetryEvent]:
        if missing_ok and not self.database.exists():
            return []
        with closing(open_readonly(self.database)) as connection:
            return read_events(connection, **filters)
