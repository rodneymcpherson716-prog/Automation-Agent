import json
from pathlib import Path
import unittest
from unittest.mock import patch
import cv2
import numpy as np
import execution_engine as live
from automation_core import Distance,resolve_target_distance
from fixture_support import load_replay_image
from vision_engine import visible_hole_lock

PROJECT=Path(__file__).resolve().parent


def _load_driver():
    local = Path(__file__).with_name('preflight.png')
    return cv2.imread(str(local)) if local.is_file() else load_replay_image('driver_preflight_fixture_20261110.png')


class LiveReadingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        live.setup()

    def test_driver_tee_target_is_separate_from_range_and_hole_distance(self):
        frame=_load_driver()
        self.assertIsNotNone(frame)
        h,w=frame.shape[:2]
        with patch.object(live,'CALIBRATION',PROJECT/'automation_accuracy.json'), \
                patch.object(live,'SWING_TEMPLATE',PROJECT/'swing_button.png'),patch.object(live,'send') as send:
            reading=live.inspect_screen(frame,dict(left=37,top=46,width=w,height=h))
        s=reading['state']
        self.assertEqual(s['distance'],282,s)
        self.assertEqual(s['club_range'],282,s)
        self.assertEqual(s['club_name'],'9.0D',s)
        self.assertEqual(s['hole'],11,s)
        self.assertEqual(s['shot'],1,s)
        self.assertEqual(s['hole_distance'],425,s)
        self.assertTrue(reading['verified'],reading)
        send.assert_not_called()

    def test_club_range_and_hole_hud_do_not_replace_hidden_aim_on_tee(self):
        frame=_load_driver()
        with patch.object(live,'read_sign_distance',return_value=None):
            state=live.shot_state(frame)
        self.assertEqual(state['club_range'],282)
        self.assertEqual(state['hole_distance'],425)
        self.assertIsNone(state['distance'])

    def test_live_second_shot_sign_border_does_not_merge_into_cloud(self):
        local=Path(__file__).with_name('approach_live.png')
        frame=cv2.imread(str(local)) if local.is_file() else load_replay_image('approach_live_fixture_20261110.png')
        self.assertIsNotNone(frame)
        h,w=frame.shape[:2]
        with patch.object(live,'CALIBRATION',PROJECT/'automation_accuracy.json'), \
                patch.object(live,'SWING_TEMPLATE',PROJECT/'swing_button.png'),patch.object(live,'send') as send:
            reading=live.inspect_screen(frame,dict(left=37,top=46,width=w,height=h))
        state=reading['state']
        self.assertEqual(state['distance'],174,reading)
        self.assertEqual(state['club_range'],187,reading)
        self.assertEqual(state['shot'],2,reading)
        self.assertEqual(state['hole'],11,reading)
        self.assertEqual(state['distance_source'],'floating_target')
        self.assertTrue(reading['verified'],reading)
        send.assert_not_called()

    def test_verified_locked_hole_hud_is_fallback_only_with_adequate_precision(self):
        value=resolve_target_distance(None,Distance(12,'ft'),True)
        self.assertEqual(value['distance'],12)
        self.assertEqual(value['distance_source'],'verified_hole_hud')
        self.assertIsNone(resolve_target_distance(None,Distance(12,'ft'),False)['distance'])
        self.assertIsNone(resolve_target_distance(None,Distance(2,'ft'),True)['distance'])
        exact=resolve_target_distance(Distance(2.4,'ft'),Distance(2,'ft'),True)
        self.assertEqual(exact['distance'],2.4)

    def test_actual_putting_lock_is_recognized_but_tee_has_no_lock(self):
        frame=load_replay_image('short_game_fixture_20261110.png')
        self.assertIsNotNone(visible_hole_lock(frame,live.find_distance_sign(frame)))
        tee=_load_driver()
        self.assertIsNone(visible_hole_lock(tee,live.find_distance_sign(tee)))

    def test_activation_raises_only_existing_window_without_game_input(self):
        with patch.object(live,'user32') as api,patch.object(live,'key_down',return_value=False), \
                patch.object(live,'send') as send:
            api.IsIconic.return_value=False
            api.GetForegroundWindow.side_effect=[20,10]
            live.activate_target_window(10)
            api.SetForegroundWindow.assert_called_once_with(10)
            send.assert_not_called()

    def test_f9_prevents_activation(self):
        with patch.object(live,'key_down',return_value=True),patch.object(live,'user32') as api:
            with self.assertRaises(KeyboardInterrupt):
                live.activate_target_window(10)
            api.SetForegroundWindow.assert_not_called()

    def test_release_uses_both_native_paths_even_when_sendinput_reports_success(self):
        with patch.object(live,'send') as send,patch.object(live,'user32') as api:
            live.mouse_up()
            send.assert_called_once_with(live.UP)
            api.mouse_event.assert_called_once_with(live.UP,0,0,0,0)

    def test_release_requires_observed_button_up(self):
        safety=live.Safety(10,{})
        safety.pressed=True
        with patch.object(live,'mouse_up') as up,patch.object(live,'key_down',return_value=False):
            safety.release()
            up.assert_called_once()
            self.assertFalse(safety.pressed)

    def test_stuck_button_retains_pending_release_and_retries_at_shutdown(self):
        safety=live.Safety(10,{})
        safety.pressed=True
        with patch.object(live,'mouse_up') as up,patch.object(live,'key_down',return_value=True), \
                patch.object(live.time,'perf_counter',side_effect=[0,1]):
            with self.assertRaisesRegex(RuntimeError,'Left button remains held'):
                safety.release()
            up.assert_called_once()
            self.assertTrue(safety.pressed)
        with patch.object(live,'mouse_up') as up,patch.object(live,'key_down',return_value=False):
            safety.close()
            up.assert_called_once()
        self.assertFalse(safety.pressed)

    def test_f9_preserves_stop_and_pending_release_after_native_release_error(self):
        safety = live.Safety(10, {})
        safety.pressed = True
        with patch.object(live, 'mouse_up', side_effect=OSError('release failed')), \
                patch.object(live, 'key_down', return_value=True):
            with self.assertRaisesRegex(KeyboardInterrupt, 'F9 emergency stop') as stopped:
                safety.check()
            self.assertTrue(safety.pressed)
            self.assertIn('Release mouse during stop: OSError: release failed', stopped.exception.__notes__)
        with patch.object(live, 'mouse_up') as up, patch.object(live, 'key_down', return_value=False):
            safety.close()
            up.assert_called_once()
        self.assertFalse(safety.pressed)

    def test_existing_held_button_blocks_another_mouse_down(self):
        safety=live.Safety(10,{})
        with patch.object(safety,'check'),patch.object(live,'key_down',return_value=True), \
                patch.object(live,'send') as send, patch.object(live,'mouse_up') as up:
            with self.assertRaisesRegex(RuntimeError,'already held'):
                safety.press()
            safety.close()
            send.assert_not_called()
            up.assert_not_called()

    def test_clicklock_disabled_only_during_input_and_restored(self):
        with patch.object(live,'clicklock_state',side_effect=[True,False,True]), \
                patch.object(live,'set_clicklock') as setting:
            with live.clicklock_disabled():
                setting.assert_called_once_with(False)
            self.assertEqual([x.args[0] for x in setting.call_args_list],[False,True])

    def test_clicklock_restored_on_emergency_stop(self):
        with patch.object(live,'clicklock_state',side_effect=[True,False,True]), \
                patch.object(live,'set_clicklock') as setting:
            with self.assertRaises(KeyboardInterrupt):
                with live.clicklock_disabled():
                    raise KeyboardInterrupt('F9')
            self.assertEqual([x.args[0] for x in setting.call_args_list],[False,True])

    def test_clicklock_restore_error_does_not_replace_emergency_stop(self):
        with patch.object(live, 'clicklock_state', side_effect=[True, False]), \
                patch.object(live, 'set_clicklock', side_effect=[None, OSError('restore failed')]):
            with self.assertRaisesRegex(KeyboardInterrupt, 'F9') as stopped:
                with live.clicklock_disabled():
                    raise KeyboardInterrupt('F9')
        self.assertIn('Restore ClickLock: OSError: restore failed', stopped.exception.__notes__)

    def test_clicklock_already_off_is_unchanged(self):
        with patch.object(live,'clicklock_state',return_value=False), \
                patch.object(live,'set_clicklock') as setting:
            with live.clicklock_disabled():
                pass
            setting.assert_not_called()

    def test_failed_clicklock_disable_blocks_input_and_restores_setting(self):
        with patch.object(live,'clicklock_state',side_effect=[True,True,True]), \
                patch.object(live,'set_clicklock') as setting:
            with self.assertRaisesRegex(RuntimeError,'remained enabled'):
                with live.clicklock_disabled():
                    self.fail('Must not enter live input with ClickLock still on')
            self.assertEqual([x.args[0] for x in setting.call_args_list],[False,True])


if __name__=='__main__':
    unittest.main(verbosity=2)
