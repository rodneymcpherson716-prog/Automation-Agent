"""Unit tests for dynamic 2-to-4 player live multiplayer HUD verification."""

from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from context_manager import ContextObserver
from game_state import turn_permission
from multiplayer_hud import DYNAMIC_MULTIPLAYER_READER_ID, DynamicMultiplayerHudReader


def _make_mp_frame(*, rows=4, active_slot=0, watching_banner=False):
    """Build a synthetic 1288x728 frame with 2-4 stacked top-right player rows."""
    frame = np.full((728, 1288, 3), (95, 130, 85), dtype=np.uint8)  # fairway green bg
    y_cursor = 42
    for slot in range(rows):
        if slot == active_slot:
            top, bottom = y_cursor, y_cursor + 32
            # Bright white active player bar across clock, label, and name area
            frame[top:bottom, 946:1240] = (245, 245, 245)
            # Dark blue score badge at x=1044..1084
            frame[top + 2:bottom - 2, 1044:1084] = (95, 68, 42)
            # Two crisp dark clock digits inside x=958..986 (height >= 12)
            frame[top + 6:top + 23, 960:970] = (30, 30, 30)
            frame[top + 6:top + 23, 974:984] = (30, 30, 30)
            # Small colorful flag icon at x=1092..1104
            frame[top + 5:top + 14, 1092:1104] = (40, 40, 220)
            # Dark username text area inside x=1112..1220
            frame[top + 6:top + 14, 1112:1210:4] = (25, 25, 25)
            y_cursor = bottom + 2
        else:
            top, bottom = y_cursor, y_cursor + 25
            # Dark slate compact inactive player row with bright white text dots
            frame[top:bottom, 1085:1236] = (75, 60, 45)
            frame[top + 7:top + 17, 1115:1215:3] = (240, 240, 240)
            y_cursor = bottom + 2
    if watching_banner:
        frame[68:96, 480:820] = (250, 250, 250)
    return frame


class DynamicMultiplayerTests(unittest.TestCase):
    def test_four_player_own_turn_grants_permission_after_two_stable_frames(self):
        frame = _make_mp_frame(rows=4, active_slot=2)

        def fake_ocr(img, psm):
            h, w = img.shape[:2]
            if w > 410 and h < 80:
                return dict(text='', confidence=0.0, words=[])
            return dict(text='tigerwould52', confidence=94.0, words=[])

        observer = ContextObserver(
            Path('.'),
            reader=fake_ocr,
            ready_reader=lambda f: True,
            multiplayer_confirmed=True,
            multiplayer_players=4,
        )
        observer.team_hud.digit_ocr = lambda patch, psm: '42'
        observer.regions = {}
        observer.observe(frame, dict(hole=4, shot=1), now=100.0)
        ctx = observer.observe(frame, dict(hole=4, shot=1), now=101.0)
        self.assertEqual(ctx['source'], DYNAMIC_MULTIPLAYER_READER_ID)
        self.assertEqual(ctx['format'], 'STROKE_PLAY')
        self.assertEqual(ctx['seconds_left'], 42)
        self.assertEqual(ctx['turn_state'], 'OWN_READY')
        self.assertEqual(len(ctx['players']), 4)
        self.assertTrue(ctx['permission']['allowed'], ctx['permission'])

    def test_four_player_opponent_turn_blocks_input(self):
        frame = _make_mp_frame(rows=4, active_slot=1, watching_banner=True)

        def fake_ocr(img, psm):
            h, w = img.shape[:2]
            if w > 410 and h < 80:
                return dict(text='WATCHING OPPONENT', confidence=96.0, words=[])
            return dict(text='williamsands9', confidence=91.0, words=[])

        observer = ContextObserver(
            Path('.'),
            reader=fake_ocr,
            ready_reader=lambda f: False,
            multiplayer_confirmed=True,
            multiplayer_players=4,
        )
        observer.team_hud.digit_ocr = lambda patch, psm: '30'
        observer.regions = {}
        observer.observe(frame, dict(hole=4, shot=2), now=100.0)
        ctx = observer.observe(frame, dict(hole=4, shot=2), now=101.0)
        self.assertEqual(ctx['turn_state'], 'WATCHING_OPPONENT')
        self.assertFalse(ctx['permission']['allowed'])
        self.assertTrue(any('watching opponent' in r for r in ctx['permission']['reasons']))

    def test_missing_clock_blocks_multiplayer_swing(self):
        frame = _make_mp_frame(rows=4, active_slot=0)

        def fake_ocr(img, psm):
            h, w = img.shape[:2]
            if w > 410 and h < 80:
                return dict(text='', confidence=0.0, words=[])
            return dict(text='tigerwould52', confidence=95.0, words=[])

        observer = ContextObserver(
            Path('.'),
            reader=fake_ocr,
            ready_reader=lambda f: True,
            multiplayer_confirmed=True,
            multiplayer_players=4,
        )
        observer.team_hud.digit_ocr = lambda patch, psm: ''
        observer.regions = {}
        observer.observe(frame, dict(hole=4, shot=1), now=100.0)
        ctx = observer.observe(frame, dict(hole=4, shot=1), now=101.0)
        self.assertFalse(ctx['permission']['allowed'])
        self.assertIn('turn timer unreadable', ctx['permission']['reasons'])

    def test_solo_or_single_row_frame_is_rejected(self):
        frame = _make_mp_frame(rows=1, active_slot=0)
        reader = DynamicMultiplayerHudReader(
            lambda img, psm: dict(text='tigerwould52', confidence=95.0, words=[]),
            lambda f: True,
            expected_players=4,
            digit_ocr=lambda patch, psm: '30',
        )
        hud = reader.read(frame)
        self.assertFalse(hud['valid'])
        self.assertIn('roster rows unverified', hud['reason'])

    def test_fullscreen_1080p_padding_and_activation_bypass_titlebar(self):
        import execution_engine as live
        from unittest.mock import Mock

        pad = live.fullscreen_chrome_pad(1920, 1080)
        self.assertEqual(pad, (12, 49, 12, 13))
        rect = dict(left=1920, top=0, width=1920, height=1080, fullscreen=True, chrome_pad=pad)
        fs_bgra = np.zeros((1080, 1920, 4), dtype=np.uint8)
        sct = Mock()
        sct.grab.return_value = fs_bgra
        captured = live.capture(sct, rect)
        self.assertEqual(captured.shape, (1142, 1944, 3))
        # Ensure mss.grab only receives pure geometry keys (no chrome_pad/fullscreen).
        sct.grab.assert_called_once_with(dict(left=1920, top=0, width=1920, height=1080))
        vrect = live.frame_rect(rect, captured)
        self.assertEqual(vrect, dict(left=1908, top=-49, width=1944, height=1142))
        # Fullscreen activation should never call click_target_titlebar.
        with (patch.object(live, 'user32') as api,
              patch.object(live, 'key_down', return_value=False),
              patch.object(live, 'rect_of', return_value=rect),
              patch.object(live, 'click_target_titlebar') as caption):
            api.IsIconic.return_value = False
            api.GetForegroundWindow.side_effect = [0, 10]
            with patch.object(live.time, 'perf_counter', side_effect=[0.0, 2.5, 2.5, 2.6, 2.7]):
                live.activate_target_window(10)
        caption.assert_not_called()


if __name__ == '__main__':
    unittest.main()
