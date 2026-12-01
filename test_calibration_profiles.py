"""Exercise the calibration workflow without opening a live target application window."""

from contextlib import redirect_stdout
from io import StringIO
from itertools import count
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from vision.calibration.calibration_tool import calibrate
from vision.calibration.profile_manager import ProfileManager, Region
from vision.calibration.stroke import _save_new_recording, record_stroke


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.manager = ProfileManager(Path(folder) / 'profiles.json')
        self.frame = SimpleNamespace(shape=(720, 1280, 3))

    def test_skip_retry_undo_preview_and_save_use_only_accepted_regions(self):
        first, final = Region(100, 100, 80, 40), Region(120, 130, 100, 80)
        wind = Region(78, 40, 64, 24)
        choices = ['r', 'a', 's', 'u', 'a', 's', 's', 'p', 's', 'y']
        selections = [first, final, None, None, wind, None, None]
        with redirect_stdout(StringIO()), patch('builtins.input', side_effect=choices), \
                patch('vision.calibration.calibration_tool.select_region', side_effect=selections), \
                patch('vision.calibration.calibration_tool.show_preview') as preview:
            self.assertTrue(calibrate(self.frame, self.manager))
        accepted = {'distance': final, 'wind': wind}
        self.assertEqual(self.manager.load()[(1280, 720)], accepted)
        self.assertEqual(preview.call_count, 2)
        preview.assert_called_with(self.frame, accepted)

    def test_backup_restore_and_scaling_preserve_layout(self):
        original, replacement = Region(100, 100, 80, 40), Region(120, 100, 80, 40)
        self.manager.save(1280, 720, {'distance': original})
        self.manager.save(1280, 720, {'distance': replacement})
        self.manager.restore()
        profiles = self.manager.load()
        self.assertEqual(profiles[(1280, 720)]['distance'], original)
        self.assertEqual(self.manager.resolve(profiles, 2560, 1440), {'distance': Region(200, 200, 160, 80)})
        self.assertEqual(self.manager.resolve(profiles, 1024, 768), {})

    def test_restart_then_cancel_leaves_saved_profile_in_place(self):
        original = Region(100, 100, 80, 40)
        self.manager.save(1280, 720, {'distance': original})
        with redirect_stdout(StringIO()), patch('builtins.input', side_effect=['a', 'x', 'q']), \
                patch('vision.calibration.calibration_tool.select_region', return_value=Region(140, 120, 80, 40)):
            self.assertFalse(calibrate(self.frame, self.manager))
        self.assertEqual(self.manager.load()[(1280, 720)], {'distance': original})

    def test_manual_recording_requires_valid_cycles_and_preserves_existing_file(self):
        destination = self.manager.path.parent / 'last_manual_stroke.json'
        recording = {
            'width': 1288,
            'height': 728,
            'samples': [
                dict(t=0.0, x=.70, y=.96, down=True),
                dict(t=1.2, x=.70, y=.70, down=False),
                dict(t=2.0, x=.70, y=.70, down=True),
                dict(t=2.04, x=.70, y=.70, down=False),
            ],
        }
        with self.assertRaises(ValueError):
            _save_new_recording(destination, dict(recording, samples=recording['samples'][:-1]))
        self.assertFalse(destination.exists())
        _save_new_recording(destination, recording)
        self.assertEqual(json.loads(destination.read_text()), recording)
        with self.assertRaises(FileExistsError):
            _save_new_recording(destination, dict(recording, width=1440))
        self.assertEqual(json.loads(destination.read_text()), recording)

    def test_manual_recorder_waits_for_foreground_without_counting_focus_click(self):
        controller = Mock(F9=0x78)
        controller.find_target_window.return_value = 7
        controller.rect_of.return_value = dict(left=0, top=0, width=1288, height=728)
        controller.user32.GetForegroundWindow.side_effect = [20] + [7] * 8
        held = iter([True, False, True, True, False, False, True, False])
        controller.key_down.side_effect = lambda key: next(held) if key == 1 else False
        controller.cursor.side_effect = [(914, 698), (914, 590), (914, 488),
                                          (914, 488), (914, 488), (914, 488)]
        destination = self.manager.path.parent / 'manual_recording.json'
        with redirect_stdout(StringIO()), patch('vision.calibration.stroke.time.sleep'), \
                patch('vision.calibration.stroke.time.perf_counter', side_effect=count(step=.1)):
            record_stroke(controller, destination, countdown=0)
        samples = json.loads(destination.read_text())['samples']
        self.assertEqual(len(samples), 6)
        self.assertTrue(samples[0]['down'])
        self.assertAlmostEqual(samples[0]['y'], 698 / 728)
