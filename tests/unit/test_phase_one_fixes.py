"""Deterministic unit tests covering DB, Telemetry, Runtime, Vision, and zero-coverage modules."""

from contextlib import closing
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from context_manager import ControllerLock
from database.database import make_session_factory
from database.services import ShotService, StatsService
from database.unit_of_work import UnitOfWork
import environmental_evidence as env_ev
from exceptions.database_exceptions import CreateError
import multiplayer_hud as mp_hud
import round_manager
import shot_store
from telemetry.analytics import TelemetryAnalytics
from telemetry.audit import _details
from telemetry.models import ExecutionTelemetry, ShotTelemetry
from telemetry.putts import _capture_putts
from telemetry.repository import TelemetryRepository
from vision import ball_spin, regions as vision_regions
from vision.calibration.profile_manager import ProfileManager, Region
from vision_engine import PowerCalibration, triangle_vector, visible_hole_lock


class DatabaseFixTests(unittest.TestCase):
    def test_manual_shot_without_result_does_not_block_later_result_record(self):
        with TemporaryDirectory() as tmp:
            db = Path(tmp) / 'caddie.sqlite3'
            factory = make_session_factory(db)
            try:
                service = ShotService(factory)
                state = dict(hole=3, par=4, shot=1, distance=150, unit='yd', mode='FULL', lie='FAIRWAY')
                rec = dict(club='7I', power=95.0)
                shot, result = service.save_manual_shot(state, rec, {}, club_name='7I', power=95.0)
                self.assertIsNone(result)
                # Recording the actual result later must succeed instead of hitting UNIQUE(shot_id).
                with UnitOfWork(factory) as uow:
                    saved = uow.results.record_result(shot_id=shot['id'], distance_to_pin=12.0, surface='GREEN')
                    self.assertEqual(saved['shot_id'], shot['id'])
                # WAL mode enabled for file-backed DB.
                with closing(sqlite3.connect(db)) as raw:
                    mode = raw.execute('PRAGMA journal_mode').fetchone()[0].lower()
                    self.assertEqual(mode, 'wal')
            finally:
                factory.kw['bind'].dispose()

    def test_schema_check_constraints_reject_negative_values_when_low_is_null(self):
        factory = make_session_factory(':memory:')
        try:
            with self.assertRaises(CreateError):
                with UnitOfWork(factory) as uow:
                    uow.wind.create(low_mph=None, high_mph=-5.0)
            with self.assertRaises(CreateError):
                with UnitOfWork(factory) as uow:
                    uow.clubs.create(name='   ')
        finally:
            factory.kw['bind'].dispose()

    def test_unit_of_work_clears_repos_on_exit_and_tolerates_double_exit(self):
        factory = make_session_factory(':memory:')
        try:
            uow = UnitOfWork(factory)
            with uow:
                self.assertIsNotNone(uow.shots)
            self.assertIsNone(uow.session)
            self.assertFalse(hasattr(uow, 'shots'))
            self.assertFalse(uow.__exit__(None, None, None))
        finally:
            factory.kw['bind'].dispose()

    def test_repository_update_rejects_empty_values_and_putt_mode_is_case_insensitive(self):
        factory = make_session_factory(':memory:')
        try:
            from database.models import PlaySession
            with UnitOfWork(factory) as uow:
                play = PlaySession(session_uuid='u-1')
                uow.session.add(play)
                uow.session.flush()
                shot = uow.shots.log_shot(session_id=play.id, mode='putt', distance=12.0)
                self.assertEqual(shot['target_unit'], 'ft')
                with self.assertRaises(ValueError):
                    uow.shots.update(shot['id'])
        finally:
            factory.kw['bind'].dispose()

    def test_stats_service_handles_empty_database(self):
        factory = make_session_factory(':memory:')
        try:
            stats = StatsService(factory)
            self.assertEqual(stats.average_distance_by_club(), [])
            self.assertEqual(stats.clubs_by_proximity(100, 150), [])
            self.assertEqual(stats.average_distance_to_pin(), {'average_pin_feet': None, 'samples': 0})
        finally:
            factory.kw['bind'].dispose()


class TelemetryFixTests(unittest.TestCase):
    def test_latest_attempts_does_not_overwrite_verified_outcome_with_later_none(self):
        with TemporaryDirectory() as tmp:
            repo = TelemetryRepository(Path(tmp) / 'telemetry.sqlite3')
            t0 = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
            verified = ShotTelemetry(
                event_id='e1', timestamp=t0, round_id='r1', shot_id='s1', hole_number=1,
                club='7I', distance_yards=150.0, success=True, result_distance_remaining=9.0,
            )
            unverified_later = ShotTelemetry(
                event_id='e2', timestamp=t0 + timedelta(seconds=5), round_id='r1', shot_id='s1', hole_number=1,
                club='7I', distance_yards=150.0, success=None, result_distance_remaining=None,
            )
            repo.append_many([verified, unverified_later])
            analytics = TelemetryAnalytics(repo)
            summary = analytics.club_performance()['7I']
            self.assertEqual(summary['verified_outcomes'], 1)
            self.assertEqual(summary['success_rate'], 1.0)

    def test_repository_get_recent_failures_supports_limit_and_creates_indexes(self):
        with TemporaryDirectory() as tmp:
            db = Path(tmp) / 'telemetry.sqlite3'
            repo = TelemetryRepository(db)
            t0 = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
            repo.append_many([
                ExecutionTelemetry(event_id=f'f{i}', execution_id=f'ex{i}', timestamp=t0 + timedelta(seconds=i),
                                   round_id='r1', shot_id=f's{i}', action_name='swing', completed=False, error_message='err')
                for i in range(5)
            ])
            self.assertEqual(len(repo.get_recent_failures(limit=2)), 2)
            with closing(sqlite3.connect(db)) as conn:
                indexes = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}
                self.assertIn('telemetry_events_time', indexes)
                self.assertIn('telemetry_events_shot', indexes)

    def test_audit_details_preserves_top_level_fields_when_state_omits_them(self):
        event = {'stroke': 2, 'distance_unit': 'yd', 'state': {'hole': 4, 'mode': 'FULL'}}
        details = _details(event)
        self.assertEqual(details['stroke'], 2)
        self.assertEqual(details['distance_unit'], 'yd')

    def test_putt_capture_converts_yard_unit_putt_distance_to_feet(self):
        with TemporaryDirectory() as tmp:
            db = Path(tmp) / 'shots.sqlite3'
            capture = {
                'schema': 1,
                'kind': 'new_shot_capture',
                'shot_id': 'run1:hole_01_shot_02',
                'outcome': 'complete',
                'before': {'hole': 1, 'shot': 2, 'mode': 'PUTT', 'distance': 10.0, 'unit': 'yd'},
                'after': {'hole': 1, 'shot': 2, 'mode': 'PUTT'},
                'verification': {
                    'before_tigerwould52_turn': True,
                    'before_distance': True,
                    'result_belongs_to_tigerwould52': True,
                },
                'result': {'holed_out': True},
            }
            shot_store.record_capture(db, Path(tmp) / 'run1' / 'hole_01_shot_02_capture.json', capture)
            with closing(sqlite3.connect(db)) as conn:
                conn.row_factory = sqlite3.Row
                putts = _capture_putts(conn, None)
                self.assertEqual(putts['run1:hole_01_shot_02']['distance_ft'], 30.0)


class VisionAndRuntimeFixTests(unittest.TestCase):
    def test_triangle_vector_handles_blank_and_degenerate_patches_without_nan(self):
        blank = np.zeros((30, 30, 3), dtype=np.uint8)
        self.assertIsNone(triangle_vector(blank))
        self.assertIsNone(triangle_vector(np.empty((0, 0, 3), dtype=np.uint8)))

    def test_visible_hole_lock_handles_negative_sign_coords_safely(self):
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        self.assertIsNone(visible_hole_lock(frame, (-50, -50, 20, 20)))

    def test_power_calibration_curve_handles_null_elevation_and_wind_records(self):
        cal = PowerCalibration([
            {'verified': True, 'mode': 'FULL', 'unit': 'yd', 'club_name': '7I', 'club_range': 160,
             'elevation_ft': None, 'wind_mph': None, 'shot_id': 's1', 'power': 0.5, 'travel': 80},
            {'verified': True, 'mode': 'FULL', 'unit': 'yd', 'club_name': '7I', 'club_range': 160,
             'elevation_ft': 0.0, 'wind_mph': 0.0, 'shot_id': 's2', 'power': True, 'travel': 100},
        ])
        state = dict(mode='FULL', unit='yd', club_name='7I', club_range=160, putt=False)
        self.assertIsNone(cal.curve(state))

    def test_profile_manager_accepts_near_aspect_ratios_and_rejects_corrupt_keys(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'regions.json'
            pm = ProfileManager(path)
            pm.save(1288, 728, {'wind': Region(100, 50, 120, 40), 'distance': Region(1200, 700, 88, 28)})
            resolved = ProfileManager.resolve(pm.load(), 1280, 720)
            self.assertIn('wind', resolved)
            self.assertIn('distance', resolved)
            # Clamped inside 1280x720
            self.assertLessEqual(resolved['distance'].x + resolved['distance'].w, 1280)
            self.assertLessEqual(resolved['distance'].y + resolved['distance'].h, 720)
            # Corrupt keys rejected
            path.write_text(json.dumps({'schema': 1, 'profiles': {'0x720': {}}}), encoding='utf-8')
            with self.assertRaises(ValueError):
                pm.load()

    def test_vision_regions_hud_crop_handles_custom_and_non_group_regions(self):
        frame = np.zeros((728, 1288, 3), dtype=np.uint8)
        custom = {'wind': Region(80, 45, 90, 30), 'distance': Region(500, 200, 100, 40)}
        with patch.object(vision_regions, '_regions', return_value=custom):
            got = []
            vision_regions.hud_crop(frame, 'wind', (.061, .063, .129, .100), lambda f, b: got.append(b))
            vision_regions.hud_crop(frame, 'distance', (0, 0, 1, 1), lambda f, b: got.append(b))
            self.assertEqual(len(got), 2)
            for bounds in got:
                self.assertTrue(all(0.0 <= v <= 1.0 for v in bounds))

    def test_ball_spin_matches_synthetic_templates_and_abstains_on_ambiguity(self):
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        rng = np.random.default_rng(42)
        t_back = rng.integers(0, 255, size=(24, 24), dtype=np.uint8)
        t_top = rng.integers(0, 255, size=(24, 24), dtype=np.uint8)
        frame[10:34, 10:34] = cv2.cvtColor(t_back, cv2.COLOR_GRAY2BGR)
        with patch.object(ball_spin, 'selected_region', return_value=Region(10, 10, 24, 24)), \
                patch.object(ball_spin, '_templates', return_value={'BACKSPIN': t_back, 'TOPSPIN': t_top}):
            reading = ball_spin.read_ball_spin(frame)
            self.assertIsNotNone(reading)
            self.assertEqual(reading['direction'], 'BACKSPIN')
            self.assertGreaterEqual(reading['confidence'], 0.94)
        # Missing region abstains
        with patch.object(ball_spin, 'selected_region', return_value=None):
            self.assertIsNone(ball_spin.read_ball_spin(frame))

    def test_environmental_evidence_rejects_empty_or_none_shot_id(self):
        state = {'wind': {'low_mph': 5, 'high_mph': 7, 'screen_dx': 0.0, 'screen_dy': 1.0}}
        evidence = {'accuracy_trace': {'shot_id': None, 'clicked': True, 'target': 500, 'samples': [{'edge': 500}]}}
        self.assertIsNone(env_ev.observe_wind_trigger(state, evidence, None))
        evidence['accuracy_trace']['shot_id'] = ''
        self.assertIsNone(env_ev.observe_wind_trigger(state, evidence, ''))
        evidence['accuracy_trace']['shot_id'] = 'shot_1'
        evidence['accuracy_trace']['samples'] = [{'edge': 490}, {'edge': 495}, {'edge': 500}]
        result = env_ev.observe_wind_trigger(state, evidence, 'shot_1')
        self.assertIsNotNone(result)
        self.assertEqual(result['recent_meter_movement'], 'right')

    def test_multiplayer_hud_roster_rows_and_ocr_error_handling(self):
        frame = np.zeros((728, 1288, 3), dtype=np.uint8)
        _, rows, meta = mp_hud.roster_rows(frame)
        self.assertEqual(rows, [])
        self.assertIn('missing', meta['reason'])
        # Error dict returned by reader must carry default text/confidence keys
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(7)
            templates = []
            for player, team in (('tigerwould52', 'GREEN'), ('ally', 'GREEN'), ('opp1', 'GOLD'), ('opp2', 'GOLD')):
                img = rng.integers(128, 255, size=(12, 40), dtype=np.uint8)
                p = root / f'{player}.png'
                cv2.imwrite(str(p), img)
                templates.append({'player': player, 'team': team, 'file': p.name,
                                  'sha256': hashlib.sha256(p.read_bytes()).hexdigest()})
            spec = {'format': 'ALTERNATE_SHOT', 'reader': mp_hud.TEAM_HUD_READER_ID,
                    'roster_templates': templates, 'shot_templates': []}
            reader = mp_hud.TeamHudReader(root, spec, lambda img, psm: {'error': 'timeout'}, lambda f: None)
            out = reader._ocr(np.zeros((10, 10), dtype=np.uint8), 7)
            self.assertEqual(out['text'], '')
            self.assertEqual(out['confidence'], 0.0)
            self.assertEqual(out['error'], 'timeout')

    def test_round_manager_next_hole_rejects_bool_and_controller_lock_acquire_close(self):
        with self.assertRaises(RuntimeError):
            round_manager.next_hole(True)
        self.assertEqual(round_manager.next_hole(18), 1)
        with TemporaryDirectory() as tmp:
            lock = ControllerLock(Path(tmp) / 'ctrl.lock')
            lock.acquire()
            try:
                lock2 = ControllerLock(Path(tmp) / 'ctrl.lock')
                with self.assertRaises(RuntimeError):
                    lock2.acquire()
            finally:
                lock.close()


if __name__ == '__main__':
    unittest.main(verbosity=2)
