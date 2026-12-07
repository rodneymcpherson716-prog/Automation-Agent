"""Guard test proving replay fixtures and tests work with automation_debug/ unavailable."""

from pathlib import Path
import re
import unittest
from unittest.mock import patch

import fixture_support

ROOT = Path(__file__).resolve().parents[2]


class ReplayIsolationGuardTests(unittest.TestCase):
    def test_no_test_file_directly_opens_untracked_automation_debug_reads(self):
        """Every test reading external replay inputs must go through fixture_support or fixtures/."""
        offenders = []
        # Allow tempdir writes/reads like Path(folder)/'automation_debug/...' or DEBUG=root/'automation_debug'
        direct_read = re.compile(
            r"(?:ROOT|PROJECT|FIXTURES|LOCAL|root)\s*/\s*f?['\"]automation_debug(?:/|\\)(?!manual_bunker/synthetic)"
        )
        for path in sorted(ROOT.glob('test_*.py')):
            text = path.read_text(encoding='utf-8-sig')
            for lineno, line in enumerate(text.splitlines(), 1):
                if 'automation_debug' not in line:
                    continue
                # Ignore tempdir patches and synthetic test folder creations
                if any(tok in line for tok in ('DEBUG=', 'Path(folder)', 'Path(root)', 'fixture-session', 'offline')):
                    continue
                if direct_read.search(line):
                    offenders.append(f'{path.name}:{lineno}: {line.strip()}')
        self.assertEqual(offenders, [], 'Direct automation_debug reads remain:\n' + '\n'.join(offenders))

    def test_committed_fixtures_resolve_with_automation_debug_disabled(self):
        """Prove committed fixtures load when automation_debug/ fallback is completely disabled."""
        required_files = [
            'driver_selection_fixture.json',
            'manual_stroke_synthetic.json',
            'alternate_shot_v1/profile.json',
            'alternate_shot_v1/frame_own_tee_90s.png',
            'driver_preflight_fixture_20261110.png',
            'bunker_transition_fixture_20261110.png',
            'short_game_fixture_20261110.png',
            'pitch_eleven_fixture_20261110.png',
            'v48_before_shot_1.png',
            'v47_before_shot_1.png',
            'nine_hole_putt_reference_20261112.png',
            'solo_profile_tee_20261111.png',
            'power_check_5.png',
            'green_return_review.png',
            'multiplayer_20261111_070215/frame_000.png',
            'runs/20261110_142623_d97cc5cd/shot_03_plan.json',
            'runs/20261112_015125_4dcc7340/context_00021.png',
            'runs/20261118_034307_26a058c3/stopped_frame.png',
            'runs/20261117_220207_51c60201/ready_wait_1.png',
            'runs/20261118_025714_0df1a399/hole_01_shot_03_plan.json',
        ]
        with patch.dict('os.environ', {'AUTOMATION_DISABLE_LOCAL_DEBUG_FIXTURES': '1'}):
            for rel in required_files:
                resolved = fixture_support.replay_fixture(rel)
                self.assertTrue(resolved.is_file(), f'Missing committed fixture: {rel}')
                self.assertNotIn('automation_debug', resolved.parts)

    def test_missing_local_only_replay_raises_clean_skip_when_debug_unavailable(self):
        with patch.object(fixture_support, 'ALLOW_LOCAL_DEBUG_FALLBACK', False):
            with self.assertRaises(unittest.SkipTest):
                fixture_support.replay_fixture('nonexistent_capture_9999.png')
            with self.assertRaises(unittest.SkipTest):
                fixture_support.replay_run_dir('nonexistent_run_9999')

    def test_driver_selection_and_multiplayer_run_without_automation_debug(self):
        import test_driver_selection
        import test_multiplayer_hud

        with patch.object(fixture_support, 'ALLOW_LOCAL_DEBUG_FALLBACK', False):
            loader = unittest.TestLoader()
            suite = unittest.TestSuite([
                loader.loadTestsFromModule(test_driver_selection),
                loader.loadTestsFromModule(test_multiplayer_hud),
            ])
            result = unittest.TestResult()
            suite.run(result)
        self.assertEqual(result.testsRun, 16)
        self.assertEqual(len(result.failures), 0, result.failures)
        self.assertEqual(len(result.errors), 0, result.errors)
        self.assertEqual(len(result.skipped), 0, result.skipped)


if __name__ == '__main__':
    unittest.main(verbosity=2)
