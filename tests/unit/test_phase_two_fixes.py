"""Unit tests for Phase Two: config, telemetry completeness, learning fixes, and high-value coverage."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, Mock, patch

import cv2
import numpy as np
from mss.exception import ScreenShotError

import automation_learning as al
import config
import game_state
import learning_data
import main as cli_main
import shot_capture
from agent.round_recovery import (
    MAX_RECOVERY_SECONDS,
    POST_RECOVERY_WATCHDOG_SECONDS,
    RoundCapture,
    UnresolvedObservation,
    observation_windows,
)
from telemetry.analytics import TelemetryAnalytics
from telemetry.audit import replay
from telemetry.repository import TelemetryRepository


class ConfigAndDisplayTests(unittest.TestCase):
    def test_defaults_and_env_overrides(self):
        with patch.dict('os.environ', {}, clear=True):
            self.assertEqual(config.get_player(), 'tigerwould52')
            self.assertEqual(config.player_display_name(), 'Tigerwould52')
            display = config.get_display_config()
            self.assertEqual(display['resolution'], (1366, 768))
            self.assertEqual(display['monitor'], 2)
            self.assertTrue(display['fullscreen'])
            self.assertTrue(config.is_supported_frame_size(1288, 728))
            self.assertTrue(config.is_supported_frame_size(1366, 768))
            self.assertTrue(config.is_supported_frame_size(1920, 1080))
            self.assertFalse(config.is_supported_frame_size(800, 600))

        env = {
            'AUTOMATION_PLAYER': '  ProGolfer99  ',
            'AUTOMATION_DISPLAY_WIDTH': '2560',
            'AUTOMATION_DISPLAY_HEIGHT': '1440',
            'AUTOMATION_DISPLAY_MONITOR': '1',
            'AUTOMATION_DISPLAY_FULLSCREEN': 'false',
        }
        with patch.dict('os.environ', env, clear=True):
            self.assertEqual(config.get_player(), 'progolfer99')
            self.assertEqual(config.player_display_name(), 'Progolfer99')
            display = config.get_display_config()
            self.assertEqual(display['resolution'], (2560, 1440))
            self.assertEqual(display['monitor'], 1)
            self.assertFalse(display['fullscreen'])
            self.assertTrue(config.is_supported_frame_size(2560, 1440))

    def test_invalid_env_values_fall_back_safely(self):
        env = {
            'AUTOMATION_PLAYER': '   ',
            'AUTOMATION_DISPLAY_WIDTH': '-10',
            'AUTOMATION_DISPLAY_HEIGHT': 'abc',
            'AUTOMATION_DISPLAY_MONITOR': '0',
            'AUTOMATION_DISPLAY_FULLSCREEN': 'maybe',
        }
        with patch.dict('os.environ', env, clear=True):
            self.assertEqual(config.get_player(), 'tigerwould52')
            display = config.get_display_config()
            self.assertEqual(display['resolution'], (1366, 768))
            self.assertEqual(display['monitor'], 2)
            self.assertTrue(display['fullscreen'])

    def test_automation_player_propagates_across_game_state_learning_and_capture(self):
        with patch.dict('os.environ', {'AUTOMATION_PLAYER': 'alicegolf'}, clear=False):
            ctx = dict(
                source='solo_user_confirmed_live_hud',
                format='SOLO_STROKE',
                players=['alicegolf'],
                active_player='alicegolf',
                ball_owner='alicegolf',
                turn_state='OWN_READY',
                ready_controls=True,
                solo_session_confirmed=True,
                stable_frames=2,
                observed_at=100.0,
                solo_evidence=dict(
                    user_confirmed=True,
                    player_header_visible=True,
                    swing_and_meter_visible=True,
                    multiplayer_conflicts_absent=True,
                ),
            )
            perm = game_state.turn_permission(ctx, now=101.0)
            self.assertTrue(perm['allowed'], perm)
            state = dict(player=True, hole=1, shot=1, mode='FULL', putt=False, lie='TEE',
                         distance=280.0, unit='yd', club_name='DR', club_range=290.0, club_unit='yd',
                         elevation_ft=0.0,
                         wind=dict(low_mph=0, high_mph=0, mean_mph=0, screen_dx=0, screen_dy=0),
                         previous_stats=dict(carry_yd=200.0, roll_yd=10.0, power_pct=85),
                         game_context=dict(ctx, permission=perm))
            self.assertTrue(learning_data.solo_owner(state))
            after = deepcopy(state)
            after.update(shot=2, motion=dict(scene_motion_observed=True),
                         movement_verification='video motion plus stable stroke/HUD advance',
                         fresh_stats=dict(carry_yd=250.0, roll_yd=20.0, power_pct=95))
            cap = shot_capture.build_shot_capture('run1:1', state, after, 0.95, {'power': 0.95}, None, 'next')
            self.assertTrue(cap['verification']['before_tigerwould52_turn'])
            self.assertTrue(cap['verification']['result_belongs_to_tigerwould52'])
            self.assertEqual(cap['result']['owner'], 'alicegolf')

            # Wrong player produces dynamic display name in rejection reason
            wrong_ctx = dict(ctx, active_player='bob')
            wrong_perm = game_state.turn_permission(wrong_ctx, now=101.0)
            self.assertFalse(wrong_perm['allowed'])
            self.assertIn('Alicegolf', ' '.join(wrong_perm['reasons']))


class TelemetryCompletenessTests(unittest.TestCase):
    def test_replayed_controller_run_populates_all_analytics_metrics(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            runs_dir = root / 'runs'
            run_dir = runs_dir / 'round-complete'
            run_dir.mkdir(parents=True)
            db = root / 'telemetry.sqlite3'
            stamp1 = '2026-12-01T10:00:00+00:00'
            stamp2 = '2026-12-01T10:01:00+00:00'
            stamp3 = '2026-12-01T10:02:00+00:00'

            # Shot 1: approach with wind, followed recommendation, spin_advice, attributed success
            events = [
                dict(time=stamp1, event='shot_planned', shot_id='round-complete:hole_01_1',
                     state=dict(hole=1, shot=1, mode='FULL', distance=150, unit='yd', lie='FAIRWAY', club_name='7I'),
                     plan=dict(power=0.92, recommended_club='7I', objective='approach',
                               spin_advice={'recommended_spin': 'backspin'})),
                dict(time=stamp1, event='new_shot_capture', shot_id='round-complete:hole_01_1',
                     result_attributed=True),
                # Shot 2: holed putt on hole 1 with round_score=71
                dict(time=stamp2, event='shot_planned', shot_id='round-complete:hole_01_2',
                     state=dict(hole=1, shot=2, mode='PUTT', distance=6, unit='ft', lie='GREEN', club_name='PUTTER'),
                     plan=dict(power=0.22, recommended_club='PUTTER')),
                dict(time=stamp3, event='new_shot_capture', shot_id='round-complete:hole_01_2',
                     result_attributed=True),
            ]
            (run_dir / 'events.jsonl').write_text(
                '\n'.join(json.dumps(e) for e in events) + '\n', encoding='utf-8'
            )

            solo_ctx = dict(
                source='solo_user_confirmed_live_hud', format='SOLO_STROKE',
                players=['tigerwould52'], active_player='tigerwould52', ball_owner='tigerwould52',
                solo_evidence=dict(
                    user_confirmed=True, player_header_visible=True,
                    swing_and_meter_visible=True, multiplayer_conflicts_absent=True,
                ),
            )
            shot1_capture = dict(
                schema=1, kind='new_shot_capture', shot_id='round-complete:hole_01_1',
                outcome='next',
                performance=dict(stage_seconds=dict(execution=2.5)),
                spin_advice=dict(recommended_spin='backspin'),
                before=dict(
                    player=True, hole=1, shot=1, par=4, mode='FULL', unit='yd', distance=150.0,
                    club_name='7I', club_range=165.0, club_unit='yd', lie='FAIRWAY',
                    wind=dict(low_mph=8, high_mph=10, mean_mph=9.0, heading_degrees=45.0),
                    game_context=solo_ctx,
                ),
                after=dict(player=True, hole=1, shot=2, game_context=solo_ctx),
                swing=dict(requested_power_fraction=0.92, observed_meter_power_fraction=0.91),
                result=dict(
                    success=True,
                    final_position=dict(lie='GREEN', distance_to_hole=dict(value=6.0, unit='ft')),
                ),
                verification=dict(
                    before_tigerwould52_turn=True, before_distance=True, before_lie=True,
                    before_wind=True, result_belongs_to_tigerwould52=True,
                ),
            )
            (run_dir / 'hole_01_shot_01_capture.json').write_text(json.dumps(shot1_capture), encoding='utf-8')

            shot2_capture = dict(
                schema=1, kind='new_shot_capture', shot_id='round-complete:hole_01_2',
                outcome='complete',
                performance=dict(stage_seconds=dict(execution=1.8)),
                before=dict(
                    player=True, hole=1, shot=2, par=4, mode='PUTT', unit='ft', distance=6.0,
                    club_name='PUTTER', club_range=30.0, club_unit='ft', lie='GREEN',
                    wind=dict(low_mph=0, high_mph=0, mean_mph=0.0, heading_degrees=0.0),
                    game_context=solo_ctx,
                ),
                after=dict(
                    player=True, hole=1, complete=True,
                    putt_completion_evidence='repeated_holed_out',
                    motion=dict(scene_motion_observed=True),
                    scorecard=dict(total=71),
                    game_context=solo_ctx,
                ),
                swing=dict(requested_power_fraction=0.22, observed_meter_power_fraction=0.23),
                result=dict(success=True, actual_score=71),
                verification=dict(
                    before_tigerwould52_turn=True, before_distance=True, before_lie=True,
                    before_wind=True, result_belongs_to_tigerwould52=True,
                ),
            )
            (run_dir / 'hole_01_shot_02_capture.json').write_text(json.dumps(shot2_capture), encoding='utf-8')

            replay(db, runs_dir)
            repo = TelemetryRepository(db)
            analytics = TelemetryAnalytics(repo)
            shots = repo.get_round_shots('round-complete')
            self.assertEqual(len(shots), 2)
            approach_shot = next(s for s in shots if s.shot_id == 'round-complete:hole_01_1')
            putt_shot = next(s for s in shots if s.shot_id == 'round-complete:hole_01_2')

            self.assertEqual(approach_shot.spin_type, 'backspin')
            self.assertIs(approach_shot.wind_adjusted, True)
            self.assertIs(approach_shot.recommendation_followed, True)
            self.assertIs(putt_shot.wind_adjusted, False)
            self.assertEqual(putt_shot.hole_putts, 1)
            self.assertEqual(putt_shot.round_score, 71)

            metrics = analytics.performance_metrics()
            self.assertEqual(metrics.rounds_played, 1)
            self.assertEqual(metrics.average_score, 71.0)
            self.assertEqual(metrics.average_putts_per_hole, 1.0)
            self.assertEqual(metrics.successful_recommendations_pct, 100.0)
            self.assertAlmostEqual(analytics.wind_adjustment_accuracy(), 2.0)


class AutomationLearningFixTests(unittest.TestCase):
    def _base_state(self, **changes):
        ctx = dict(
            source='solo_user_confirmed_live_hud', format='SOLO_STROKE',
            players=['tigerwould52'], active_player='tigerwould52', ball_owner='tigerwould52',
            permission=dict(allowed=True), lie='FAIRWAY',
            confidence=dict(lie=0.96, hazards=0.95),
            solo_evidence=dict(
                user_confirmed=True, player_header_visible=True,
                swing_and_meter_visible=True, multiplayer_conflicts_absent=True,
            ),
        )
        st = dict(
            player=True, hole=2, shot=2, mode='FULL', putt=False, lie='FAIRWAY',
            distance=150.0, unit='yd', club_name='7I', club_range=170.0, club_unit='yd',
            elevation_ft=0.0, green_speed=10.0,
            wind=dict(low_mph=0, high_mph=0, mean_mph=0, screen_dx=0.0, screen_dy=0.0),
            game_context=ctx,
        )
        st.update(changes)
        return st

    def _champion(self):
        return dict(
            version='v-test',
            metrics=dict(
                validation=dict(learned=dict(p90=4.0)),
                audit=dict(learned=dict(p90=4.0)),
            ),
            params=dict(
                unit='yd',
                roll_envelope=2.0,
                observed_recovery_failure_rate=0.0,
                recovery_labels=0,
                power_min=0.1,
                power_max=1.0,
                carry_min=10.0,
                carry_max=200.0,
                weights=[0.0, 1.0, 0.0, 0.0, 0.0],
                intercept=0.0,
                slope=170.0,
            ),
        )

    def test_recommend_does_not_mutate_options_and_avoids_multiple_hazards(self):
        with TemporaryDirectory() as folder:
            learner = al.ShadowLearning(Path(folder), session_id='s1')
            try:
                st1 = self._base_state(distance=150.0, elevation_ft=5.0)
                learner.note_club(st1)
                stored_before = deepcopy(learner.options[(2, 2)])

                # Two hazards: laying up short of hazard #1 (145..160) puts target around 135,
                # which overlaps hazard #2 (128..140) -> must lay up short of hazard #2 as well!
                hazards = [
                    dict(unit='yd', current_aim=True, kind='WATER', start=128.0, end=140.0),
                    dict(unit='yd', current_aim=True, kind='BUNKER', start=145.0, end=160.0),
                ]
                st2 = self._base_state(distance=150.0, elevation_ft=-12.0, verified_hazards=hazards)
                st2['game_context']['hazards'] = hazards

                with patch.object(learner, 'champion', return_value=self._champion()), \
                     patch.object(al, 'inverse', side_effect=lambda params, opt, target: min(1.0, max(0.1, target / 170.0))), \
                     patch.object(al, 'forward', side_effect=lambda params, opt, power: power * 170.0):
                    rec = learner.recommend(st2)

                # self.options must NEVER be mutated by recommend()
                self.assertEqual(learner.options[(2, 2)], stored_before)
                self.assertIsNotNone(rec['selected'])
                self.assertLessEqual(rec['selected']['target'], 118.0)
                self.assertFalse(rec['selected']['hazard_overlap'])
            finally:
                learner.db.close()

    def test_begin_shot_handles_none_plan_and_rebuild_is_idempotent(self):
        with TemporaryDirectory() as folder:
            learner = al.ShadowLearning(Path(folder), session_id='s1')
            try:
                st = self._base_state()
                snap = learner.begin_shot('s1:1', st, None)
                self.assertIsNone(snap['selected_power'])
                # Second call returns cached prediction cleanly
                self.assertEqual(learner.begin_shot('s1:1', st, {'power': 0.5})['id'], 's1:1')
                # Repeated rebuild on same group does not raise IntegrityError
                r1 = learner.rebuild('FULL:FAIRWAY:7I:170:yd')
                r2 = learner.rebuild('FULL:FAIRWAY:7I:170:yd')
                self.assertEqual(r1['version'], r2['version'])
            finally:
                learner.db.close()

    def test_sync_existing_skips_already_imported_manual_records(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            records_dir = root / 'calibration' / 'manual_bunker' / 'records'
            records_dir.mkdir(parents=True)
            rec = dict(id='rec-001', kind='manual_bunker_shot', measurement_verified=False,
                       recorded_at_utc='2026-12-01T00:00:00+00:00')
            (records_dir / 'rec-001.json').write_text(json.dumps(rec), encoding='utf-8')
            learner = al.ShadowLearning(root, session_id='s1')
            try:
                first = learner.sync_existing()
                self.assertEqual(first['added'], 1)
                with patch.object(al, 'manual_record', side_effect=AssertionError('should not re-hash')) as mr:
                    second = learner.sync_existing()
                self.assertEqual(second['added'], 0)
                mr.assert_not_called()
            finally:
                learner.db.close()


class RoundRecoveryCoverageTests(unittest.TestCase):
    def test_observation_windows_progress_resets_recovery_stage_and_hard_deadline_raises(self):
        clock = [0.0]
        progress_val = [0]
        safety = Mock(complete_round=True)

        def fake_perf():
            return clock[0]

        with patch('agent.round_recovery.time.perf_counter', side_effect=fake_perf):
            gen = observation_windows(safety, 10, 'Waiting', started=0.0, progress=lambda: progress_val[0])
            self.assertIs(next(gen), False)
            # Trigger first recovery attempt at t=10
            clock[0] = 10.0
            self.assertIs(next(gen), True)
            self.assertEqual(safety.recover_vision.call_count, 1)
            # Progress advances -> resets recovery_stage back to 0!
            progress_val[0] = 1
            clock[0] = 15.0
            self.assertIs(next(gen), False)
            # Jump past hard_deadline (180s) -> raises UnresolvedObservation immediately
            clock[0] = MAX_RECOVERY_SECONDS + 1.0
            with self.assertRaises(UnresolvedObservation):
                next(gen)

    def test_observation_windows_three_attempts_then_watchdog_unresolved(self):
        clock = [0.0]
        safety = Mock(complete_round=True)
        with patch('agent.round_recovery.time.perf_counter', side_effect=lambda: clock[0]):
            gen = observation_windows(safety, 10, 'Stuck HUD', started=0.0)
            clock[0] = 10.0
            self.assertIs(next(gen), True)
            clock[0] = 20.0
            self.assertIs(next(gen), True)
            clock[0] = 30.0
            self.assertIs(next(gen), True)
            self.assertEqual(safety.recover_vision.call_count, 3)
            clock[0] = 30.0 + POST_RECOVERY_WATCHDOG_SECONDS + 0.1
            with self.assertRaises(UnresolvedObservation):
                next(gen)

    def test_round_capture_context_manager_blank_retry_stroke_reraise_and_timeout(self):
        safety = Mock(stroke_in_progress=False)
        good_frame = np.full((10, 10, 3), 128, dtype=np.uint8)
        blank_frame = np.zeros((10, 10, 3), dtype=np.uint8)

        # 1) Blank frame triggers reopen + recover_vision + retry, then succeeds
        bad_source = Mock()
        bad_source.grab.return_value = blank_frame
        bad_source.close.side_effect = OSError('handle closed')
        good_source = Mock()
        good_source.grab.return_value = good_frame
        with patch('agent.round_recovery.mss.MSS', side_effect=[bad_source, good_source]):
            with RoundCapture(safety) as cap:
                result = cap.grab({'left': 0, 'top': 0, 'width': 10, 'height': 10})
        np.testing.assert_array_equal(result, good_frame)
        safety.recover_vision.assert_called_once()
        good_source.close.assert_called_once()

        # 2) stroke_in_progress re-raises ScreenShotError immediately without recovery
        safety_stroke = Mock(stroke_in_progress=True)
        err_source = Mock()
        err_source.grab.side_effect = ScreenShotError('lost')
        with patch('agent.round_recovery.mss.MSS', return_value=err_source):
            cap = RoundCapture(safety_stroke)
            with self.assertRaises(ScreenShotError):
                cap.grab({})

        # 3) Timeout after MAX_RECOVERY_SECONDS raises RuntimeError
        safety_timeout = Mock(stroke_in_progress=False)
        t = [0.0]

        def advance():
            val = t[0]
            t[0] += MAX_RECOVERY_SECONDS + 1.0
            return val

        with patch('agent.round_recovery.mss.MSS', side_effect=OSError('no display')), \
             patch('agent.round_recovery.time.perf_counter', side_effect=advance):
            cap = RoundCapture(safety_timeout)
            with self.assertRaises(RuntimeError):
                cap.grab({})


class MainCliCoverageTests(unittest.TestCase):
    def test_load_image_and_capture_window_and_read_shot(self):
        with TemporaryDirectory() as folder:
            img_path = Path(folder) / 'shot.png'
            frame = np.full((20, 20, 3), 200, dtype=np.uint8)
            cv2.imwrite(str(img_path), frame)
            loaded = cli_main.load_image(img_path)
            self.assertEqual(loaded.shape, (20, 20, 3))
            with self.assertRaises(ValueError):
                cli_main.load_image(Path(folder) / 'missing.png')

        fake_live = MagicMock()
        fake_live.find_target_window.return_value = 42
        fake_live.user32.GetForegroundWindow.return_value = 99
        with patch.dict('sys.modules', {'execution_engine': fake_live}):
            with self.assertRaises(RuntimeError):
                cli_main.capture_window()

        fake_live.user32.GetForegroundWindow.return_value = 42
        fake_live.rect_of.return_value = dict(left=0, top=0, width=1920, height=1080)
        fake_live.capture.return_value = frame
        fake_live.shot_state.return_value = dict(distance=150, mode='FULL', unit='yd')
        with patch.dict('sys.modules', {'execution_engine': fake_live}):
            captured = cli_main.capture_window()
            self.assertIs(captured, frame)
            self.assertEqual(cli_main.read_shot(frame)['distance'], 150)

    def test_main_cli_paths_record_and_error_handling(self):
        # 1) Default demo shot without --image/--capture
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(cli_main.main([]), 0)
        self.assertIn('adjusted yd', out.getvalue())

        # 2) --record without --image or --capture exits 2
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                cli_main.main(['--record'])
            self.assertEqual(ctx.exception.code, 2)

        # 3) --image --record with 'y' saves to custom SQLite DB
        with TemporaryDirectory() as folder:
            root = Path(folder)
            img = root / 'shot.png'
            db = root / 'shots.db'
            cv2.imwrite(str(img), np.full((10, 10, 3), 100, dtype=np.uint8))
            sample_state = dict(distance=150, mode='FULL', unit='yd',
                                wind=dict(mean_mph=5, screen_dy=0.5))
            with patch.object(cli_main, 'read_shot', return_value=sample_state), \
                 patch('builtins.input', side_effect=['y', '7I', '92.5']), \
                 redirect_stdout(io.StringIO()):
                self.assertEqual(cli_main.main(['--image', str(img), '--record', '--database', str(db)]), 0)
            self.assertTrue(db.is_file())

            # 4) Empty club input exits with code 1
            with patch.object(cli_main, 'read_shot', return_value=sample_state), \
                 patch('builtins.input', side_effect=['y', '   ']), \
                 redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    cli_main.main(['--image', str(img), '--record', '--database', str(db)])
                self.assertEqual(ctx.exception.code, 1)

            # 5) Invalid power float exits with code 1
            with patch.object(cli_main, 'read_shot', return_value=sample_state), \
                 patch('builtins.input', side_effect=['y', '7I', 'not-a-float']), \
                 redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    cli_main.main(['--image', str(img), '--record', '--database', str(db)])
                self.assertEqual(ctx.exception.code, 1)

            # 6) Missing sqlalchemy exits with code 1
            with patch.object(cli_main, 'read_shot', return_value=sample_state), \
                 patch('builtins.input', side_effect=['y']), \
                 patch.object(cli_main, 'find_spec', return_value=None), \
                 redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    cli_main.main(['--image', str(img), '--record', '--database', str(db)])
                self.assertEqual(ctx.exception.code, 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
