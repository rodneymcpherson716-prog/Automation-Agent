"""Locate offline test data without substituting it for live calibration."""

import hashlib
from pathlib import Path
from unittest import SkipTest


TEST_STROKE = Path(__file__).resolve().parent / 'fixtures' / 'manual_stroke_synthetic.json'


def historical_fixture(path, *, sha256=None):
    if not path.is_file():
        raise SkipTest(f'Historical fixture unavailable: {path.name}')
    if sha256 is not None and hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
        raise SkipTest(f'Archived reference is different from local calibration: {path.name}')
    return path
