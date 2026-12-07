"""Locate offline test data without substituting it for live calibration."""

import hashlib
import os
from pathlib import Path
from unittest import SkipTest

ROOT = Path(__file__).resolve().parent
FIXTURES_DIR = ROOT / 'fixtures'
TEST_STROKE = FIXTURES_DIR / 'manual_stroke_synthetic.json'
# Set to False (or set AUTOMATION_DISABLE_LOCAL_DEBUG_FIXTURES=1) to prove zero
# runtime dependency on automation_debug/.
ALLOW_LOCAL_DEBUG_FALLBACK = True


def _local_fallback_enabled():
    flag = os.environ.get('AUTOMATION_DISABLE_LOCAL_DEBUG_FIXTURES', '').strip().lower()
    if flag in ('1', 'true', 'yes', 'on'):
        return False
    return bool(ALLOW_LOCAL_DEBUG_FALLBACK)


def historical_fixture(path, *, sha256=None):
    path = Path(path)
    if not path.is_file():
        raise SkipTest(f'Historical fixture unavailable: {path.name}')
    if sha256 is not None and hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
        raise SkipTest(f'Archived reference is different from local calibration: {path.name}')
    return path


def replay_fixture(relative_path, *, local_root=ROOT):
    """Resolve a committed fixture first, falling back to local automation_debug/ or SkipTest."""
    rel = Path(relative_path)
    candidates = [FIXTURES_DIR / 'replay' / rel, FIXTURES_DIR / rel]
    if _local_fallback_enabled():
        candidates.append(Path(local_root) / 'automation_debug' / rel)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise SkipTest(f'Local replay fixture unavailable: {rel.as_posix()}')


def replay_run_dir(run_id, *, local_root=ROOT):
    """Resolve a committed replay run directory first, falling back to local automation_debug/runs/."""
    candidates = [FIXTURES_DIR / 'replay' / 'runs' / run_id, FIXTURES_DIR / 'runs' / run_id]
    if _local_fallback_enabled():
        candidates.append(Path(local_root) / 'automation_debug' / 'runs' / run_id)
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    raise SkipTest(f'Local replay run unavailable: {run_id}')


def load_replay_image(relative_path, *, local_root=ROOT):
    """Load a replay PNG safely via OpenCV, skipping cleanly if local capture is absent."""
    import cv2

    path = replay_fixture(relative_path, local_root=local_root)
    frame = cv2.imread(str(path))
    if frame is None:
        raise SkipTest(f'Unreadable replay fixture image: {path.name}')
    return frame
