"""Read a spin indicator only against reviewed local templates."""

from functools import lru_cache
from pathlib import Path

import cv2

from runtime_compat import resolve_calibration_path
from vision.regions import selected_region


@lru_cache(maxsize=1)
def _templates():
    root = Path(__file__).resolve().parents[1]
    result = {}
    for label in ('BACKSPIN', 'TOPSPIN', 'NEUTRAL'):
        path = resolve_calibration_path(root, 'spin_templates', label.lower() + '.png')
        if path.is_file():
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if image is not None and image.std() > 0:
                result[label] = image
    return result


def read_ball_spin(frame):
    region = selected_region('spin', frame)
    if region is None:
        return None
    patch = cv2.cvtColor(frame[region.y:region.y + region.h, region.x:region.x + region.w],
                         cv2.COLOR_BGR2GRAY)
    scores = []
    for label, template in _templates().items():
        height, width = template.shape
        if height <= patch.shape[0] and width <= patch.shape[1]:
            score = float(cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED).max())
            scores.append((score, label))
    scores.sort(reverse=True)
    if len(scores) < 2 or scores[0][0] < .94 or scores[0][0] - scores[1][0] < .05:
        return None
    confidence, label = scores[0]
    return dict(direction=label, confidence=confidence, source='reviewed_spin_templates')
