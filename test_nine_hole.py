import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
import tempfile
import unittest
import cv2
import numpy as np
import execution_engine as live
from agent.round_recovery import UnresolvedObservation, observation_windows
from agent.shot_pipeline import ShotTiming
from fixture_support import TEST_STROKE, load_replay_image
from vision_engine import Session,quick_putt_badge,read_putter_range
from round_manager import ContinueNotReady, scorecard, run_round, continue_to_tee, next_hole
import test_putt_freshness as freshness_tests

ROOT=Path(__file__).parent

class NineHoleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        live.setup()

    def test_actual_live_putt_decimal_and_units(self):
        frame=load_replay_image('nine_hole_putt_reference_20261112.png')
        badge=quick_putt_badge(frame,live.find_distance_sign(frame),live.ocr_text)
        self.assertIsNotNone(badge)
        self.assertEqual((badge['distance'],badge['unit']),(17.5,'ft'))
        self.assertAlmostEqual(badge['elevation_ft'],.05)

    def test_hidden_putt_unit_and_number_refuse(self):
        frame=load_replay_image('nine_hole_putt_reference_20261112.png')
        sign=live.find_distance_sign(frame);x,y,w,h=sign
        for region in ((x+int(.69*w),y+int(.12*w),x+w,y+int(.40*w)),
                       (x+int(.12*w),y+int(.06*w),x+int(.74*w),y+int(.40*w))):
            altered=frame.copy();a,b,c,d=region;altered[b:d,a:c]=0
            self.assertIsNone(quick_putt_badge(altered,sign,live.ocr_text))

    def test_faded_target_cannot_turn_five_point_nine_into_nine_point_nine(self):
        frame=load_replay_image('v47_before_shot_1.png')
        sign=live.find_distance_sign(frame)
        self.assertIsNone(quick_putt_badge(frame,sign,live.ocr_text))
        state=live.shot_state(frame)
        self.assertEqual((state['distance'],state['unit']),(5.9,'ft'))

    def test_actual_putter_range_excludes_arrow_artifact(self):
        frame=load_replay_image('nine_hole_putt_reference_20261112.png')
        state=live.shot_state(frame)
        self.assertEqual((state['club_range'],state['club_unit']),(30.,'ft'))
        self.assertEqual(json.loads(json.dumps(state))['raw']['putter_range_evidence']['glyph_bounds'],
                         state['raw']['putter_range_evidence']['glyph_bounds'])

    def test_real_30_150_300_ranges_keep_all_digits(self):
        for path,value in (('nine_hole_putt_reference_20261112.png',30),
            ('runs/20261112_034917_3d0c2dc8/ready_wait_4.png',150),
            ('runs/20261112_040025_fd6264f3/ready_wait_4.png',300)):
            frame=load_replay_image(path)
            with self.subTest(value=value):
                self.assertEqual(read_putter_range(frame,live.ocr_text)['value'],value)

    def fifty_frame(self):
        frame=load_replay_image('nine_hole_putt_reference_20261112.png')
        source=load_replay_image('runs/20261112_034917_3d0c2dc8/ready_wait_4.png')
        h,w=frame.shape[:2];left,top=int(.122*w),int(.938*h)
        digits=source[top:int(.966*h),left:int(.172*w)]
        frame[top:int(.966*h),left:int(.172*w)]=20
        frame[top+6:top+17,left+13:left+20]=digits[6:17,15:22]
        frame[top+6:top+17,left+21:left+28]=digits[6:17,24:31]
        return frame

    def test_fifty_cannot_become_five_when_zero_is_hidden(self):
        frame=self.fifty_frame()
        self.assertEqual(read_putter_range(frame,live.ocr_text)['value'],50)
        h,w=frame.shape[:2]
        frame[int(.938*h)+6:int(.938*h)+17,int(.122*w)+21:int(.122*w)+28]=20
        self.assertIsNone(read_putter_range(frame,live.ocr_text))

    def test_visible_five_foot_range_is_accepted_when_centred(self):
        frame=self.fifty_frame();h,w=frame.shape[:2]
        left,top=int(.122*w),int(.938*h)
        five=frame[top+6:top+17,left+13:left+20].copy()
        frame[top:int(.966*h),left:int(.172*w)]=20
        frame[top+6:top+17,left+17:left+24]=five
        found=read_putter_range(frame,live.ocr_text)
        self.assertIsNotNone(found)
        self.assertEqual((found['value'],found['unit']),(5.,'ft'))

    def test_partially_cropped_fifty_is_never_accepted_as_five(self):
        for removed_columns in (1,2,4,7):
            frame=self.fifty_frame();h,w=frame.shape[:2]
            left,top=int(.122*w),int(.938*h)
            frame[top+6:top+17,left+28-removed_columns:left+28]=20
            found=read_putter_range(frame,live.ocr_text)
            self.assertTrue(found is None or found['value']!=5.)

    def test_range_conflict_digit_count_and_unit_conflict_refuse(self):
        frame=self.fifty_frame()
        for votes in (['50','60'],['5','5'],['50','50','FT','F'],['50','50','FT','TF']):
            with self.subTest(votes=votes):
                self.assertIsNone(read_putter_range(frame,Mock(side_effect=votes)))

    def test_erased_unit_cannot_be_inferred_from_putt_mode(self):
        frame=self.fifty_frame();h,w=frame.shape[:2]
        frame[int(.966*h):int(.989*h),int(.125*w):int(.149*w)]=0
        self.assertIsNone(read_putter_range(frame,live.ocr_text))

    def test_golf_hud_and_permanent_scorecard_label_do_not_complete(self):
        frame=load_replay_image('nine_hole_putt_reference_20261112.png')
        self.assertIsNone(scorecard(frame,Mock(return_value=['SCORECARD'])))

    def test_result_modal_requires_all_labels_and_two_continue_reads(self):
        frame=np.zeros((728,1288,3),np.uint8)
        cv2.rectangle(frame,(355,223),(930,550),(250,250,250),-1)
        cv2.rectangle(frame,(820,510),(914,537),(105,105,105),-1)
        ocr=Mock(side_effect=[['SCORECARD STATS METER STATS']*2,['PUTTS PAR'],['CONTINUE']*2])
        self.assertIsNotNone(scorecard(frame,ocr))
        ocr=Mock(side_effect=[['SCORECARD STATS METER STATS']*2,['PUTTS PAR'],['CONTINUE','EXIT']])
        self.assertIsNone(scorecard(frame,ocr))

    def test_nine_completions_and_only_eight_advances(self):
        game=SimpleNamespace(completed=False,completed_hole=None)
        controller=SimpleNamespace(GAME=game,DIAGNOSTICS=Mock())
        def hole(*args, **kwargs):
            game.completed_hole=9+controller.run_hole.call_count
            return 'complete'
        controller.run_hole=Mock(side_effect=hole)
        with patch('round_manager.continue_to_tee', side_effect=lambda *args: {'hole':args[-1]+1,'shot':1}) as advance:
            result=run_round(controller,Mock(),None,{},None,9,15)
        self.assertEqual(result['completed_holes'],list(range(10,19)))
        self.assertEqual(advance.call_count,8)
        self.assertEqual([call.kwargs['expected_start'] for call in controller.run_hole.call_args_list],
                         [None]+[{'hole':hole,'shot':1} for hole in range(11,19)])

    def test_completion_round_plays_all_nine_with_slow_plans_and_interrupted_bunker_stroke(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        game = Mock()
        game.observer.practice_shot_seconds = 0
        game.arm_stroke.return_value = None
        safety = Mock(complete_round=True, presses_sent=0)
        frame = np.zeros((20, 20, 3), dtype=np.uint8)
        current = {}
        clock = [0.]
        focus_interrupted_hole = 4

        def ready(*args, expected, **kwargs):
            hole, stroke = expected['hole'], expected['shot']
            current.clear()
            current.update(hole=hole, shot=stroke, mode='FULL', putt=False, player=True, unit='yd', club_unit='yd')
            if stroke == 4:
                clock[0] += 1
                current.update(lie='FAIRWAY', club_name='DR', club_range=220., distance=180., elevation_ft=0.,
                               distance_source='verified_hole_hud', verified_hazards=[
                                   dict(kind='WATER', start=165, end=200, unit='yd', current_aim=True)])
            else:
                clock[0] += 61
                current.update(lie='TEE' if stroke == 1 else 'BUNKER', club_name='DR' if stroke == 1 else 'SW',
                               club_range=100., distance=50., elevation_ft=0.)
            return dict(current), frame

        def swing(*args):
            safety.presses_sent += 1
            if current['hole'] == focus_interrupted_hole and current['shot'] == 3:
                raise live.RoundFocusInterrupted('focus interrupted')
            return args[5]

        def result_after_stroke(*args, **kwargs):
            if current['shot'] == 1:
                return 'next', dict(hole=current['hole'], shot=3, lie='BUNKER', extra_strokes=1)
            if current['hole'] == 9 and current['shot'] == 3:
                return 'next', dict(hole=9, shot=4, lie='FAIRWAY')
            return 'complete', dict(hole=current['hole'], complete=True)

        with (patch.multiple(live, DEBUG=root, GAME=game, DIAGNOSTICS=Mock(), POWER_MODEL=None),
              patch.object(live, 'ShotTiming', side_effect=lambda **kwargs: ShotTiming(lambda: clock[0], **kwargs)),
              patch.object(live, 'park_on_meter'), patch.object(live, 'stable_state', side_effect=ready),
              patch.object(live, 'select_club', side_effect=lambda *args, **kwargs: (args[3], args[4])),
              patch.object(live, 'ready_meter', return_value=Mock()), patch.object(live, 'ShotObserver'),
              patch.object(live, 'execute_stroke', side_effect=swing) as execute,
              patch.object(live, 'wait_until_next', side_effect=result_after_stroke),
              patch.object(live, 'learning_event') as learning,
              patch('round_manager.continue_to_tee', side_effect=lambda *args: {'hole': args[-1]+1, 'shot': 1}) as advance):
            result = run_round(live, safety, None, {}, Mock(), 9, 0, expected_start={'hole': 1, 'shot': 1})
        self.assertEqual(result['completed_holes'], list(range(1, 10)))
        self.assertEqual(advance.call_count, 8)
        self.assertEqual([call.args[5] for call in execute.call_args_list], [.5, .55] * 9 + [155 / 220])
        self.assertEqual(game.arm_stroke.call_args.kwargs, {'ranked': True})
        self.assertEqual(sum(call.args[0] == 'finish_shot' for call in learning.call_args_list), 19)
        safety.release.assert_called_once()

    def test_stalled_round_recovers_then_restarts_observation_and_stops_without_input(self):
        safety = Mock(complete_round=True)
        now = [0.]
        with patch('agent.round_recovery.time.perf_counter', side_effect=lambda: now[0]):
            windows = observation_windows(safety, 300, 'Waiting for a verified state', started=0)
            self.assertFalse(next(windows))
            now[0] = 10
            self.assertTrue(next(windows))
            self.assertEqual(safety.recover_vision.call_count, 1)
            now[0] = 20
            self.assertTrue(next(windows))
            self.assertEqual(safety.recover_vision.call_count, 2)
            now[0] = 30
            self.assertTrue(next(windows))
            self.assertEqual(safety.recover_vision.call_count, 3)
            now[0] = 44
            self.assertFalse(next(windows))
            now[0] = 45
            with self.assertRaisesRegex(UnresolvedObservation, 'unresolved after three recovery attempts'):
                next(windows)
        safety.press.assert_not_called()

    def test_unresolved_target_returns_to_one_fresh_detection_cycle_then_stops(self):
        safety = Mock(complete_round=True)
        game = Mock(completed=False)
        diagnostics = Mock()
        errors = [
            UnresolvedObservation('target unavailable'),
            UnresolvedObservation('target still unavailable'),
        ]
        with (patch.multiple(live, GAME=game, DIAGNOSTICS=diagnostics),
              patch.object(live, 'park_on_meter'),
              patch.object(game, 'wait_for_turn'),
              patch.object(live, 'stable_state', side_effect=errors) as detect):
            with self.assertRaisesRegex(RuntimeError, 'after 1 fresh detection cycle'):
                live.run_hole(safety, None, {}, Mock())
        self.assertEqual(detect.call_count, 2)
        unavailable = [call for call in diagnostics.event.call_args_list
                       if call.args[0] == 'target_measurement_unavailable']
        self.assertEqual(len(unavailable), 2)
        self.assertEqual(unavailable[0].kwargs['input_sent'], False)
        safety.press.assert_not_called()

    def test_completion_detection_returns_none_and_marks_target_unavailable(self):
        safety = Mock(complete_round=True)
        diagnostics = Mock()
        with (patch.multiple(live, DIAGNOSTICS=diagnostics, GAME=None),
              patch.object(live, 'observation_windows', side_effect=UnresolvedObservation('target unavailable'))):
            self.assertIsNone(live.stable_state(safety, None, {}, expected={'hole': 1, 'shot': 1}))
        diagnostics.state.assert_called_once()
        self.assertEqual(diagnostics.state.call_args.args[0], 'target_unavailable')
        self.assertEqual(diagnostics.state.call_args.args[1]['state'], 'TARGET_UNAVAILABLE')
        safety.press.assert_not_called()

    def test_completion_reacquires_continue_if_button_changes_before_input(self):
        controller = SimpleNamespace(capture=Mock(), ocr_variants=Mock())
        safety = Mock(complete_round=True)
        button = {'button': [1, 2, 3, 4]}
        with (patch('round_manager.scorecard', return_value=button),
              patch('round_manager._click_continue', side_effect=[
                  ContinueNotReady('button moved'), None]) as click,
              patch('round_manager.await_tee', return_value={'hole': 2, 'shot': 1}) as tee):
            self.assertEqual(continue_to_tee(controller, safety, None, {}, 1), {'hole': 2, 'shot': 1})
        self.assertEqual(click.call_count, 2)
        tee.assert_called_once()

    def test_completion_keeps_observing_until_two_solo_reads_confirm_penalty(self):
        safety = Mock(complete_round=True)
        clock = [0.]
        passes = iter([1.1, .15, .15])
        def wait(seconds):
            clock[0] += next(passes)
        safety.wait.side_effect = wait
        frame = np.zeros((30, 30, 3), dtype=np.uint8)
        game = Mock()
        context = dict(format='SOLO_STROKE', permission={'allowed': True}, concession={'eligible': False})
        game.refresh_turn_frame.side_effect = lambda safety, sct, rect, image, state, at: (image, at)
        game.inspect_ready.return_value = context
        game.refresh_solo_turn_context.return_value = (context, context['permission'])
        before = dict(hole=2, shot=1)
        after = dict(hole=2, shot=3, player=True, mode='FULL', putt=False, club_range=70, club_unit='yd')
        readings = [dict(after, shot=1), dict(after), dict(after)]
        observer = Mock()
        observer.report.return_value = {'capture_error': 'motion camera dropped'}
        with (patch.object(live, 'GAME', game), patch.object(live, 'capture', return_value=frame),
              patch.object(live.time, 'perf_counter', side_effect=lambda: clock[0]),
              patch.object(live, 'ocr_variants', return_value=[]),
              patch('round_manager.scorecard', return_value=None),
              patch.object(live, 'shot_state', side_effect=readings),
              patch.object(live, 'swing_button', return_value=(1, 1)),
              patch.object(live, 'ready_meter', return_value=Mock())):
            outcome, observed = live.wait_until_next(safety, None, {}, before, timeout=1, observer=observer)
        self.assertEqual((outcome, observed['shot'], observed['extra_strokes']), ('next', 3, 1))
        self.assertNotIn('fresh_stats', observed)
        safety.recover_vision.assert_called_once_with('Waiting to verify the last stroke')
        safety.press.assert_not_called()

    def test_short_launch_activates_the_window_and_requires_the_first_tee(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        rect = dict(left=0, top=0, width=1217, height=688)
        with patch.multiple(live, ROOT=root, DEBUG=root/'automation_debug', RECORD=TEST_STROKE,
                            POWER_OBSERVATIONS=live.POWER_OBSERVATIONS), \
                patch.object(live, 'ShadowLearning'), patch.object(live, 'capture'), \
                patch.object(live.mss, 'MSS', return_value=nullcontext()), \
                patch.object(live, 'find_target_window', return_value=42) as find, \
                patch.object(live, 'activate_target_window') as activate, \
                patch.object(live, 'rect_of', return_value=rect), patch.object(live, 'display_id'), \
                patch.object(live, 'Safety') as safety, \
                patch.object(live, 'user32'), patch.object(live, 'diagnostic_state'), \
                patch.object(live, 'clicklock_disabled', return_value=nullcontext()), \
                patch('round_manager.run_round', return_value={'outcome': 'round_complete'}) as run:
            self.assertEqual(live.main(['9', '--countdown', '0']), 0)
        find.assert_called_once_with(include_minimized=True)
        activate.assert_called_once_with(42)
        self.assertIsNone(safety.return_value.deadline)
        self.assertEqual(run.call_args.args[5:], (9, 0))
        self.assertIs(safety.return_value.complete_round, True)
        self.assertEqual(run.call_args.kwargs['expected_start'], {'hole': 1, 'shot': 1})

    def test_nine_hole_shortcut_rejects_controlled_test_before_setup_or_input(self):
        with patch.object(live, 'setup') as setup, \
                patch.object(live, 'find_target_window') as find, \
                patch.object(live, 'activate_target_window') as activate, \
                patch.object(live, 'send') as send, \
                patch('round_manager.run_round') as run:
            with self.assertRaises(SystemExit) as raised:
                live.main(['9', '--controlled-test'])
        self.assertEqual(raised.exception.code, 2)
        setup.assert_not_called()
        find.assert_not_called()
        activate.assert_not_called()
        send.assert_not_called()
        run.assert_not_called()

    def test_starting_tee_cannot_count_an_existing_completion(self):
        game = Mock(completed=True)
        with patch.object(live, 'GAME', game), patch.object(live, 'park_on_meter'), \
                patch.object(live, 'stable_state') as ready:
            with self.assertRaisesRegex(RuntimeError, 'starting tee must be verified'):
                live.run_hole(Mock(), None, {}, None, expected_start={'hole': 1, 'shot': 1})
        ready.assert_not_called()

    def test_wrong_completion_cannot_advance_after_verified_tee(self):
        game=SimpleNamespace(completed=False,completed_hole=None)
        controller=SimpleNamespace(GAME=game,DIAGNOSTICS=Mock())

        def complete(*args, **kwargs):
            game.completed_hole=12
            return 'complete'

        controller.run_hole=Mock(side_effect=complete)
        with patch('round_manager.continue_to_tee') as advance:
            with self.assertRaisesRegex(RuntimeError,'does not match the verified tee'):
                run_round(controller,Mock(),None,{},None,2,15,expected_start={'hole':11,'shot':1})
            advance.assert_not_called()

    def test_no_advance_after_unverified_hole(self):
        controller=SimpleNamespace(GAME=SimpleNamespace(completed=False),DIAGNOSTICS=Mock(),run_hole=Mock(return_value='one_shot'))
        with patch('round_manager.continue_to_tee') as advance:
            with self.assertRaisesRegex(RuntimeError,'unverified'):run_round(controller,Mock(),None,{},None,9,15)
            advance.assert_not_called()

    def test_f9_prevents_continue_capture_and_click(self):
        safety=Mock();safety.check.side_effect=KeyboardInterrupt('F9')
        controller=Mock()
        with self.assertRaises(KeyboardInterrupt):continue_to_tee(controller,safety,None,{},10)
        controller.capture.assert_not_called();safety.press.assert_not_called()

    def test_continue_is_not_reclicked_when_next_tee_is_wrong(self):
        controller=Mock();safety=Mock();safety.hwnd=1
        controller.capture.return_value=np.zeros((200,300,3),np.uint8)
        controller.stable_state.return_value=({'hole':10,'shot':4},None)
        found=dict(button=[100,100,50,20])
        with patch('round_manager.scorecard',return_value=found):
            with self.assertRaisesRegex(RuntimeError,'Next tee identity'):
                continue_to_tee(controller,safety,None,dict(left=0,top=0),10)
        self.assertEqual(safety.press.call_count,1)
        self.assertEqual(safety.release.call_count,1)
        controller.run_hole.assert_not_called()

    def test_continue_clicks_scorecard_and_intro_once_each(self):
        controller, safety = Mock(), Mock()
        safety.hwnd = 1
        controller.capture.return_value = np.zeros((728,1288,3),np.uint8)
        controller.swing_button.side_effect = [None, None, True]
        controller.stable_state.return_value = ({'hole':12,'shot':1}, None)
        score = dict(button=[820,510,94,27])
        intro = dict(kind='hole_intro',hole=12,button=[817,505,102,37])
        with patch('round_manager.scorecard',return_value=score), patch('round_manager.hole_intro',return_value=intro) as find_intro:
            result = continue_to_tee(controller,safety,None,dict(left=0,top=0),11)
        self.assertEqual(result, {'hole':12,'shot':1})
        self.assertEqual(find_intro.call_count, 2)
        self.assertEqual(safety.press.call_count, 2)
        self.assertEqual(safety.release.call_count, 2)

    def test_session_scopes_preserve_each_hole_evidence(self):
        with tempfile.TemporaryDirectory() as root:
            s=Session(root)
            for number in (1,2):
                s.scope=f'hole_{number:02d}_';s.state('shot_01_result',{'hole':number},np.zeros((10,10,3),np.uint8))
            s.close('offline_test_only')
            self.assertTrue((s.path/'hole_01_shot_01_result.json').is_file())
            self.assertTrue((s.path/'hole_02_shot_01_result.png').is_file())

    def test_calibration_shot_ids_do_not_collide_between_holes(self):
        with tempfile.TemporaryDirectory() as root:
            s=Session(root)
            s.scope='hole_01_';first=s.shot_id(1)
            s.scope='hole_02_';second=s.shot_id(1)
            s.close('offline_test_only')
            self.assertNotEqual(first,second)

    def test_hole_wrap_and_unknown_hole(self):
        self.assertEqual(next_hole(18),1)
        with self.assertRaises(RuntimeError):next_hole(None)

    def test_changed_badge_background_requires_fresh_matching_semantic_read(self):
        helper=freshness_tests.PuttFreshnessTests();helper.setUpClass()
        fresh=helper.frames[0].copy();x,y,w,h=helper.sign
        fresh[y+int(.12*h),x+int(.73*w)]=(150,150,150)
        game=helper.game(fresh)
        game.putt_reader=Mock(return_value=dict(distance=17.5,unit='ft',elevation_ft=.05))
        context=helper.renew(game)
        self.assertTrue(context['putt_revalidation']['badge_semantically_reread'])
        self.assertEqual(context['observed_at'],110.)
        self.assertEqual(context['stable_frames'],2)

    def test_changed_badge_measurement_cannot_renew_old_distance(self):
        helper=freshness_tests.PuttFreshnessTests();helper.setUpClass()
        fresh=helper.frames[0].copy();x,y,w,h=helper.sign
        fresh[y+int(.12*h),x+int(.73*w)]=(150,150,150)
        for decoded in (None,dict(distance=7.3,unit='ft',elevation_ft=.05)):
            game=helper.game(fresh);game.putt_reader=Mock(return_value=decoded)
            self.assertEqual(helper.renew(game)['observed_at'],100.)

if __name__=='__main__':unittest.main()
