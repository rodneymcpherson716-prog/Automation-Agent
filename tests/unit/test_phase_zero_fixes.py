"""Regression tests for Phase Zero security, build, and runtime-safety fixes."""

import io
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

from agent.round_recovery import observation_windows
import automation_core as core
import execution_engine as live
import runtime_compat
from telemetry.exporter import write_csv
from terrain_recording import ManualBunkerStore
from vision_engine import PowerCalibration, Session


class PhaseZeroSafetyTests(unittest.TestCase):
    def test_plan_power_rejects_nan_inf_and_bool(self):
        base = dict(distance=150.0, club_range=160.0, unit='yd', club_unit='yd', putt=False, mode='FULL')
        for bad in (float('nan'), float('inf'), float('-inf'), True, False, 0, -5):
            with self.subTest(distance=bad):
                with self.assertRaises(ValueError):
                    core.plan_power({**base, 'distance': bad})
            with self.subTest(club_range=bad):
                with self.assertRaises(ValueError):
                    core.plan_power({**base, 'club_range': bad})

    def test_power_calibration_plan_rejects_nan_wind(self):
        cal = PowerCalibration([])
        state = dict(
            distance=150.0, club_range=160.0, unit='yd', club_unit='yd',
            putt=False, mode='FULL', club_name='7I', elevation_ft=0.0,
            wind=dict(mean_mph=float('nan'), screen_dx=0.0, screen_dy=1.0),
        )
        with self.assertRaises(ValueError):
            cal.plan(state)

    def test_non_complete_round_honors_full_timeout_past_10s(self):
        class DummySafety:
            complete_round = False

        ticks = iter([0.0, 5.0, 12.0, 29.0, 30.1])
        with patch('agent.round_recovery.time.perf_counter', side_effect=ticks):
            steps = list(observation_windows(DummySafety(), timeout=30.0, reason='wait', started=0.0))
        self.assertEqual(steps, [False, False, False, False])

    def test_complete_round_recovery_deadlines_use_current_time_not_started(self):
        class DummySafety:
            complete_round = True
            recoveries = 0

            def recover_vision(self, reason):
                self.recoveries += 1

        safety = DummySafety()
        # Simulate slow OCR/recovery taking 15s on attempt 1: attempt 2 must still wait 10s (until 25s).
        ticks = iter([0.0, 10.5, 15.0, 20.0, 25.1, 26.0, 36.1, 37.0, 52.5])
        seen = []
        with patch('agent.round_recovery.time.perf_counter', side_effect=ticks):
            with self.assertRaises(RuntimeError):
                for refreshed in observation_windows(safety, timeout=90.0, reason='wait', started=0.0):
                    seen.append(refreshed)
        self.assertEqual(safety.recoveries, 3)
        # Between attempt 1 (15.0) and attempt 2 (25.1), tick at 20.0 yielded False (did NOT burst immediately).
        self.assertIn(False, seen)

    def test_safety_release_stroke_reservation_allows_zero_press_retry(self):
        guard = live.Safety(None, None)
        state = dict(hole=1, shot=1)
        guard.check_stroke_identity(state, reserve=True)
        with self.assertRaises(RuntimeError):
            guard.check_stroke_identity(state)
        guard.release_stroke_reservation(state)
        guard.check_stroke_identity(state, reserve=True)

    def test_safety_press_does_not_hold_lock_during_check_and_f9_can_abort(self):
        guard = live.Safety(123, dict(left=0, top=0, width=100, height=100))
        entered_check = threading.Event()
        abort_done = threading.Event()

        def blocking_check():
            entered_check.set()
            abort_done.wait(2.0)
            guard._check_stop()

        def trigger_abort():
            entered_check.wait(2.0)
            guard.abort('F9 emergency stop', user_stop=True)
            abort_done.set()

        thread = threading.Thread(target=trigger_abort)
        thread.start()
        with patch.object(guard, 'check', side_effect=blocking_check):
            with self.assertRaises(KeyboardInterrupt):
                guard.press()
        thread.join(timeout=2.0)
        self.assertTrue(abort_done.is_set())
        self.assertEqual(guard.presses_sent, 0)

    def test_non_user_abort_raises_runtime_error_not_keyboard_interrupt(self):
        guard = live.Safety(123, dict(left=0, top=0, width=100, height=100))
        guard.abort('Target application window moved or resized', user_stop=False)
        with self.assertRaises(RuntimeError):
            guard._check_stop()


class PhaseZeroSecurityTests(unittest.TestCase):
    def test_csv_formula_injection_is_neutralized(self):
        buf = io.StringIO()
        rows = [
            {'event_id': '=CMD|"/C calc"!A0', 'note': '+SUM(A1:A2)', 'minus': '-1+1', 'at': '@evil', 'extra': 'ignored'}
        ]
        write_csv(rows, ('event_id', 'note', 'minus', 'at'), buf)
        text = buf.getvalue()
        self.assertIn("'=CMD", text)
        self.assertIn("'+SUM", text)
        self.assertIn("'-1+1", text)
        self.assertIn("'@evil", text)
        self.assertNotIn('ignored', text)

    def test_manual_bunker_store_rejects_traversal_id(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = ManualBunkerStore(root)
            store.folder.mkdir(parents=True, exist_ok=True)
            store.pending_path.write_text(json.dumps({'status': 'pending', 'id': '../../evil'}), encoding='utf-8')
            with self.assertRaises(ValueError):
                store.finish([], one_manual_shot_confirmed=True, setup_unchanged_confirmed=True)
            with self.assertRaises(ValueError):
                store.discard()

    def test_session_rejects_path_traversal_names_and_serializes_paths(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = Session(root)
            try:
                with self.assertRaises(ValueError):
                    session.state('../escape', {'a': 1})
                with self.assertRaises(ValueError):
                    session.image('sub/escape', None)
                session.shot_stage('test_stage', label='TEST', artifact=Path('foo/bar'))
                session.close('ok', artifact=Path('foo/bar'))
            finally:
                session.console_file.close()
                session.events_file.close()

    def test_runtime_compat_rejects_path_traversal(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                runtime_compat.resolve_calibration_path(root, '..', 'outside.json')
            with self.assertRaises(ValueError):
                runtime_compat.related_calibration_path(root / 'calibration' / 'a.json', '../outside.json')


if __name__ == '__main__':
    unittest.main(verbosity=2)
