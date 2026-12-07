"""Run diagnostic session logging, artifact persistence, and SQLite indexing."""

from collections import deque
from datetime import datetime
import json
from pathlib import Path
import sqlite3
import sys
import uuid

import cv2

from exceptions.cleanup import preserve_failure
from runtime_compat import resolve_runtime_data_path
import shot_store as _shot_store
import telemetry.audit as _telemetry_audit


def _resolve_hook(name, default):
    facade = sys.modules.get('vision_engine')
    return getattr(facade, name, default) if facade is not None else default


class Session:
    def shot_id(self, number):
        return self.path.name + ':' + getattr(self, 'scope', '') + str(number)

    def __init__(self, root):
        self.root = Path(root)
        self.path = (
            self.root
            / 'automation_debug'
            / 'runs'
            / (datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8])
        )
        self.path.mkdir(parents=True)
        self.events_file = (self.path / 'events.jsonl').open('a', encoding='utf-8', buffering=1)
        self.console_file = (self.path / 'console.log').open('a', encoding='utf-8', buffering=1)
        self.status = 'started'
        self.audit_pending = False
        self.meter_frames = deque(maxlen=100)
        self.console_pending = []
        self.event('session_started', path=str(self.path), input_sent=False)

    def event(self, event, **data):
        self.events_file.write(
            json.dumps(dict(time=datetime.now().astimezone().isoformat(), event=event, **data), default=str) + '\n'
        )
        if event == 'shot_attempt_started':
            self.audit_pending = True

    def shot_stage(self, stage, *, label=None, **data):
        data = dict(screen_id=getattr(self, 'screen_id', None), **data)
        self.event(stage, **data)
        if label:
            self.write(f'{label} {json.dumps(data, sort_keys=True, default=str)}\n')

    def shot_observation(self, state, timestamp, yards_text, elevation_text):
        evidence = dict(
            hole=state.get('hole'),
            shot=state.get('shot'),
            timestamp=timestamp,
            observation_source='live_ui',
        )
        yards = state.get('distance') if state.get('unit') == 'yd' else None
        elevation = state.get('elevation_ft')
        yardage = dict(
            raw_yards_text=yards_text if state.get('unit') != 'ft' else [],
            parsed_yards=yards,
            distance=state.get('distance'),
            distance_unit=state.get('unit'),
            distance_source=state.get('distance_source'),
        )
        height = dict(
            raw_elevation_text=elevation_text,
            parsed_elevation_feet=elevation,
            elevation_detected=elevation is not None,
        )
        self.shot_stage('yardage_read', **evidence, **yardage)
        self.shot_stage('elevation_read', **evidence, **height)
        self.shot_stage('shot_telemetry', label='SHOT_TELEMETRY', **evidence, **yardage, **height)

    def write(self, text):
        # Queue console text in memory during input; flush at safe phase ends.
        self.console_pending.append(text)

    def flush_console(self):
        self.console_file.write(''.join(self.console_pending))
        self.console_pending.clear()
        self.console_file.flush()

    def _artifact_path(self, name, suffix):
        if not isinstance(name, str) or not name or '/' in name or '\\' in name or '..' in name:
            raise ValueError(f'Invalid artifact name: {name!r}')
        base = self.path.resolve()
        target = (base / (name + suffix)).resolve()
        if not target.is_relative_to(base):
            raise ValueError(f'Artifact path escapes session directory: {name!r}')
        return target

    def image(self, name, image):
        scope = getattr(self, 'scope', '')
        if scope and not name.startswith(scope):
            name = scope + name
        path = self._artifact_path(name, '.png')
        if image is not None and image.size and not cv2.imwrite(str(path), image):
            raise OSError(f'Cannot save diagnostic image: {path}')
        return str(path)

    def state(self, name, state, frame=None):
        scope = getattr(self, 'scope', '')
        if scope and not name.startswith(scope):
            name = scope + name
        self._artifact_path(name, '.json').write_text(json.dumps(state, indent=2, default=str), encoding='utf-8')
        if frame is not None:
            self.image(name, frame)

    def save_shot_capture(self, number, capture):
        name = f"{getattr(self, 'scope', '')}shot_{number:02d}_capture"
        self.state(name, capture)
        if capture.get('verification', {}).get('before_tigerwould52_turn') is not True:
            return
        try:
            database = _resolve_hook('DATABASE', _shot_store.DATABASE)
            record_fn = _resolve_hook('record_capture', _shot_store.record_capture)
            record_fn(resolve_runtime_data_path(self.root, database.name), self.path / f'{name}.json', capture)
        except (OSError, TypeError, ValueError, sqlite3.Error) as exc:
            self.event('sqlite_shot_write_failed', shot_id=capture.get('shot_id'), reason=str(exc))

    def meter(self, phase, image, value):
        # In-memory only until the stroke's time-critical input is finished.
        self.meter_frames.append((phase, image.copy(), value))

    def flush_meters(self, shot):
        frames = []
        for phase, img, value in self.meter_frames:
            preview = cv2.resize(img, (900, 60))
            cv2.putText(preview, f'{phase}: {value}', (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            frames.append(preview)
        if frames:
            self.image(f'shot_{shot:02d}_meter_trace', cv2.vconcat(frames))
        self.meter_frames.clear()

    def close(self, status, **data):
        self.status = status
        with (
            preserve_failure('Close console log', self.console_file.close),
            preserve_failure('Close event log', self.events_file.close),
        ):
            summary = json.dumps({**data, 'status': status, 'path': str(self.path)}, indent=2, default=str)
            latest = self.root / 'automation_debug' / 'latest_run.json'
            with (
                preserve_failure('Write latest run summary', latest.write_text, summary, encoding='utf-8'),
                preserve_failure('Write run summary', (self.path / 'result.json').write_text,
                                 summary, encoding='utf-8'),
            ):
                self.event('session_closed', status=status, **data)
                self.flush_console()
                if self.audit_pending:
                    try:
                        database = _resolve_hook('DATABASE', _shot_store.DATABASE)
                        index_fn = _resolve_hook('index_run', _telemetry_audit.index_run)
                        index_fn(resolve_runtime_data_path(self.root, database.name), self.path)
                    except (OSError, sqlite3.Error) as exc:
                        self.event('sqlite_audit_write_failed', reason=str(exc))
