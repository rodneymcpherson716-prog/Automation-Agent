"""One-command offline verification demo for reviewers and recruiters.

Runs completely offline with zero live game window and zero native input:
1. Replays synthetic telemetry fixtures into a temporary SQLite database.
2. Prints a safety-guard audit trace, putt analytics, and club summary.
3. Runs stdlib-only telemetry and database transaction unit tests.
4. If optional vision dependencies are installed (or --full is passed), runs the
   CI offline regression suite with Win32 input and MSS capture blocked.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CI_OFFLINE_SUITES = [
    'test_shot_pipeline',
    'test_calibration_profiles',
    'test_shot_capture',
    'test_runtime_compat',
    'test_telemetry',
    'test_database_transactions',
    'test_recommendations',
    'test_putt_evidence',
    'test_game_intelligence',
    'test_shot_clock',
    'test_repeated_hud_offline',
    'test_caption_focus',
    'test_driver_selection',
    'test_multiplayer_hud',
    'tests.unit.test_dynamic_multiplayer',
    'tests.unit.test_replay_isolation',
    'tests.unit.test_phase_zero_fixes',
    'tests.unit.test_phase_one_fixes',
    'tests.unit.test_phase_two_fixes',
]


def _run_cli(args: list[str]) -> dict | list:
    cmd = [sys.executable, '-m', 'telemetry', *args]
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, check=True)
    return json.loads(proc.stdout)


def run_telemetry_walkthrough() -> dict:
    with tempfile.TemporaryDirectory(prefix='automation-agent-demo-') as tmp:
        db_path = str(Path(tmp) / 'demo.sqlite3')
        replay = _run_cli(['--database', db_path, 'replay', '--runs', 'fixtures/telemetry_demo'])
        audit = _run_cli(['--database', db_path, 'audit', '--run-id', 'demo-blocked'])
        putts = _run_cli(['--database', db_path, 'putts'])
        summary = _run_cli(['--database', db_path, 'summary'])
    return dict(replay=replay, blocked_audit=audit, putts=putts, summary=summary)


def run_stdlib_tests() -> tuple[int, int]:
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromNames(['test_telemetry', 'test_database_transactions'])
    result = unittest.TextTestRunner(verbosity=1, stream=sys.stdout).run(suite)
    return result.testsRun, len(result.failures) + len(result.errors)


def has_full_deps() -> bool:
    for mod in ('cv2', 'mss', 'numpy'):
        try:
            __import__(mod)
        except ImportError:
            return False
    return True


def run_ci_offline_suite() -> int:
    env = dict(os.environ)
    env['AUTOMATION_DISABLE_LOCAL_DEBUG_FIXTURES'] = '1'
    env['AUTOMATION_DISABLE_OVERLAY'] = '1'
    cmd = [sys.executable, '-B', str(ROOT / 'run_offline_tests.py'), *CI_OFFLINE_SUITES]
    return subprocess.run(cmd, cwd=str(ROOT), env=env).returncode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Offline verification demo for Automation Agent.')
    parser.add_argument('--stdlib-only', action='store_true',
                        help='Run only zero-dependency telemetry demo and stdlib tests.')
    parser.add_argument('--full', action='store_true',
                        help='Require and run the full CI offline regression suite.')
    args = parser.parse_args(argv)

    print('=== 1. Offline Telemetry Replay & Safety Audit (Python stdlib only) ===', flush=True)
    data = run_telemetry_walkthrough()
    shots_in = data['replay']['shots']['inserted']
    events_in = data['replay']['events']['inserted']
    blocked_reason = data['blocked_audit'][-1]['details']['reason']
    bands = {b['center_ft']: b for b in data['putts']['distance_bands']}
    print(f'Replayed fixtures/telemetry_demo -> {shots_in} shot captures, {events_in} audit events')
    print(f'Fail-closed safety guard verified -> "{blocked_reason}"')
    print(
        'Putt analytics bands -> '
        f"5 ft make rate: {bands[5]['make_rate']:.0%} (n={bands[5]['verified_samples']}), "
        f"10 ft make rate: {bands[10]['make_rate']:.0%} (n={bands[10]['verified_samples']}), "
        f"20 ft unknown: {bands[20]['unknown']}"
    )

    print('\n=== 2. Zero-Dependency Core Unit Tests (Telemetry + SQLite Transactions) ===', flush=True)
    ran, problems = run_stdlib_tests()
    if problems:
        print(f'FAIL: {problems} test failure(s) out of {ran}')
        return 1

    if args.stdlib_only:
        print(f'\nPASS: Offline stdlib demo and {ran} unit tests succeeded.')
        return 0

    if not has_full_deps():
        if args.full:
            print('\nERROR: Full CI offline suite requires requirements.txt dependencies.')
            return 1
        print('\nOptional vision dependencies (cv2/mss/numpy) not installed; skipping full CI suite.')
        print('Install requirements.txt and rerun with --full to verify all CI offline suites.')
        print(f'\nPASS: Offline stdlib demo and {ran} unit tests succeeded.')
        return 0

    print('\n=== 3. Full CI Offline Regression Suite (Native Input & Screen Capture Blocked) ===', flush=True)
    code = run_ci_offline_suite()
    if code != 0:
        print('\nFAIL: CI offline regression suite reported failures.')
        return code

    print('\nPASS: All offline demos and CI regression suites verified with 0 native input attempts.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
