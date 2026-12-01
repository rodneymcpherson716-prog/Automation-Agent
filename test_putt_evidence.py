"""Reproduce verified putt observations from a fixed synthetic camera."""

import unittest
from contextlib import closing
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from vision.putt_evidence import PuttProfile, analyze_putt
import execution_engine as live
from shot_store import record_capture
from telemetry.putts import putt_report
from telemetry.repository import open_readonly


class PuttEvidenceTests(unittest.TestCase):
    def setUp(self):
        generator = np.random.default_rng(21)
        self.background = generator.integers(30, 180, size=(40, 95), dtype=np.uint8)
        self.ball = generator.integers(30, 245, size=(7, 7), dtype=np.uint8)
        self.cup = generator.integers(30, 245, size=(11, 11), dtype=np.uint8)
        self.profile = PuttProfile((1288, 728), (100, 70, 95, 40),
                                   (150, 120, 350, 215), self.ball, self.cup)
        ready = self.frame((300, 312))
        self.before = cv2.resize(ready, (1288, 728), interpolation=cv2.INTER_NEAREST)
        path = [(300, 300), (300, 286), (300, 274), (302, 253), (305, 226),
                (309, 201), (315, 178), (327, 146)]
        self.frames = [(index * .065, self.frame(point))
                       for index, point in enumerate(path + [path[-1]] * 5)]

    def frame(self, point):
        gray = np.full((364, 644), 90, dtype=np.uint8)
        gray[70:110, 100:195] = self.background
        gray[141:152, 295:306] = self.cup
        x, y = point
        gray[y-3:y+4, x-3:x+4] = self.ball
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    def test_verified_curve_and_settled_right_miss(self):
        readings = analyze_putt(self.before, self.frames, self.profile, verified_miss=True)
        self.assertEqual(readings['putt_break']['value'], 'right')
        self.assertGreater(readings['putt_break']['degrees'], 5)
        self.assertTrue(readings['putt_break']['verified'])
        self.assertEqual(readings['putt_miss_direction']['value'], 'right')

    def test_outcome_and_settled_ball_are_required_for_miss_direction(self):
        results = analyze_putt(self.before, self.frames, self.profile)
        self.assertIn('putt_break', results)
        self.assertNotIn('putt_miss_direction', results)
        timestamp, _ = self.frames[-1]
        self.frames[-1] = (timestamp, self.frame((338, 146)))
        results = analyze_putt(self.before, self.frames, self.profile, verified_miss=True)
        self.assertNotIn('putt_miss_direction', results)

    def test_camera_change_and_duplicate_ball_abstain(self):
        timestamp, frame = self.frames[-1]
        moved = frame.copy()
        moved[70:110, 100:195] = np.roll(moved[70:110, 100:195], 3, axis=1)
        self.frames[-1] = (timestamp, moved)
        self.assertEqual(analyze_putt(self.before, self.frames, self.profile, verified_miss=True), {})
        duplicate = self.before.copy()
        duplicate[524:538, 694:708] = cv2.resize(
            cv2.cvtColor(self.ball, cv2.COLOR_GRAY2BGR), (14, 14), interpolation=cv2.INTER_NEAREST,
        )
        self.frames[-1] = (timestamp, frame)
        self.assertEqual(analyze_putt(duplicate, self.frames, self.profile, verified_miss=True), {})

    def test_controller_capture_reaches_putt_report_with_reviewed_profile(self):
        fixture = (Path(__file__).resolve().parent / 'fixtures' / 'telemetry_demo' /
                   'demo-round' / 'hole_07_shot_01_capture.json')
        capture = json.loads(fixture.read_text(encoding='utf-8'))
        before = capture['before']
        after = dict(before, shot=before['shot'] + 1,
                     movement_verification='video motion plus stable stroke/HUD advance',
                     motion={'moving_ball_candidate_tracked': True})
        root = Path(self.enterContext(TemporaryDirectory()))
        calibration = root / 'calibration'
        calibration.mkdir()
        (calibration / 'putt_evidence.json').write_text(json.dumps(dict(
            schema=1, source_size=self.profile.source_size,
            background=self.profile.background, green=self.profile.green,
        )), encoding='utf-8')
        self.assertTrue(cv2.imwrite(str(calibration / 'putt_ball.png'), self.ball))
        self.assertTrue(cv2.imwrite(str(calibration / 'putt_cup.png'), self.cup))
        observer = SimpleNamespace(thread=None, early_frames=self.frames, frames=self.frames)
        with patch.object(live, 'ROOT', root):
            live.collect_putt_evidence(observer, self.before, before, after, 'next')
        database = root / 'shots.sqlite3'
        capture.update(after=after, outcome='next')
        self.assertTrue(record_capture(database, fixture, capture))
        with closing(open_readonly(database)) as connection:
            row, = putt_report(connection)['putts']
        self.assertEqual((row['result'], row['miss_direction'], row['break_direction']),
                         ('missed', 'right', 'right'))
        self.assertGreater(row['break_degrees'], 5)
