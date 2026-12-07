"""Measure visible putt motion in a locally reviewed, fixed-camera view."""

from dataclasses import dataclass
import json
import math

import cv2
import numpy as np


FRAME_SIZE = (644, 364)
SOURCE = 'reviewed_fixed_camera_putt'


@dataclass(frozen=True)
class PuttProfile:
    source_size: tuple
    background: tuple
    green: tuple
    ball: np.ndarray
    cup: np.ndarray


def _region(values):
    if not isinstance(values, list) or len(values) != 4 or any(type(n) is not int for n in values):
        raise ValueError('Putt evidence regions require four integer coordinates')
    x, y, w, h = values
    if x < 0 or y < 0 or min(w, h) < 16 or x + w > FRAME_SIZE[0] or y + h > FRAME_SIZE[1]:
        raise ValueError('Putt evidence region lies outside the 644x364 review image')
    return tuple(values)


def load_profile(path):
    data = json.loads(path.read_text(encoding='utf-8-sig'))
    if data.get('schema') != 1:
        raise ValueError('Unknown putt evidence profile schema')
    width, height = data['source_size']
    if type(width) is not int or type(height) is not int or width < 700 or height < 450:
        raise ValueError('Invalid source window geometry')
    background, green = _region(data['background']), _region(data['green'])
    templates = []
    for name in ('putt_ball.png', 'putt_cup.png'):
        image = cv2.imread(str(path.with_name(name)), cv2.IMREAD_GRAYSCALE)
        if image is None or min(image.shape) < 3 or image.std() < 8:
            raise ValueError(f'Missing or unusable reviewed template {name}')
        templates.append(image)
    return PuttProfile((width, height), background, green, *templates)


def _crop(frame, rect):
    x, y, width, height = rect
    return frame[y:y + height, x:x + width]


def _locate(frame, template):
    height, width = template.shape
    if height >= frame.shape[0] or width >= frame.shape[1]:
        return None
    scores = cv2.matchTemplate(frame, template, cv2.TM_CCOEFF_NORMED)
    _, best, _, (x, y) = cv2.minMaxLoc(scores)
    if best < .92:
        return None
    scores[max(0, y - height):y + height + 1, max(0, x - width):x + width + 1] = -1
    if best - scores.max() < .08:
        return None
    return np.array((x + width / 2, y + height / 2))


def _reading(value, **measurements):
    return dict(value=value, verified=True, source=SOURCE, **measurements)


def _break(samples, forward, right):
    moved = []
    for timestamp, point in samples:
        if point is None or (moved and timestamp - moved[-1][0] > .3):
            if len(moved) >= 7:
                break
            moved.clear()
        if point is not None and (not moved or np.linalg.norm(point - moved[-1][1]) >= 2):
            moved.append((timestamp, point))
    if len(moved) < 7:
        return None
    points = np.array([point for _, point in moved])
    if (np.any(np.diff(points @ forward) < -1)
            or float((points[-1] - points[0]) @ forward) < 12):
        return None
    first, last = points[2] - points[0], points[-1] - points[-3]
    if min(float(first @ forward), float(last @ forward)) < 4:
        return None
    angle = math.degrees(math.atan2(float(last @ right), float(last @ forward))
                         - math.atan2(float(first @ right), float(first @ forward)))
    if abs(angle) <= 2:
        return _reading('straight', degrees=round(angle, 1))
    if 5 <= abs(angle) <= 55:
        return _reading('right' if angle > 0 else 'left', degrees=round(angle, 1))
    return None


def analyze_putt(before, frames, profile, *, verified_miss=False):
    """Return evidence only for uniquely tracked markers against an unmoving camera."""
    if (before.shape[1], before.shape[0]) != profile.source_size or len(frames) < 5:
        return {}
    if (any(not math.isfinite(timestamp) for timestamp, _ in frames)
            or any(t2 <= t1 for (t1, _), (t2, _) in zip(frames, frames[1:], strict=False))):
        return {}
    ready = cv2.cvtColor(cv2.resize(before, FRAME_SIZE), cv2.COLOR_BGR2GRAY)
    anchor = _crop(ready, profile.background)
    green = _crop(ready, profile.green)
    start, cup = _locate(green, profile.ball), _locate(green, profile.cup)
    if anchor.std() < 8 or start is None or cup is None or np.linalg.norm(cup - start) < 12:
        return {}
    forward = (cup - start) / np.linalg.norm(cup - start)
    right = np.array((-forward[1], forward[0]))
    samples = []
    for timestamp, frame in frames:
        if frame.shape[:2] != (FRAME_SIZE[1], FRAME_SIZE[0]):
            return {}
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if np.percentile(cv2.absdiff(anchor, _crop(gray, profile.background)), 95) > 8:
            return {}
        green = _crop(gray, profile.green)
        pin = _locate(green, profile.cup)
        if pin is None or np.linalg.norm(pin - cup) > 2:
            return {}
        samples.append((timestamp, _locate(green, profile.ball)))

    evidence = {}
    bend = _break(samples, forward, right)
    if bend is not None:
        evidence['putt_break'] = bend
    settled = samples[-5:]
    if (not verified_miss or settled[-1][0] - settled[0][0] < .20
            or any(point is None for _, point in settled)
            or any(t2 - t1 > .18 for (t1, _), (t2, _) in zip(settled, settled[1:], strict=False))):
        return evidence
    positions = np.array([point for _, point in settled])
    final = positions.mean(axis=0)
    if np.max(np.linalg.norm(positions - final, axis=1)) > 1.5 or np.linalg.norm(final - start) < 8:
        return evidence
    along, lateral = (float((final - cup) @ axis) for axis in (forward, right))
    if abs(lateral) >= max(3, 1.25 * abs(along)):
        direction = 'right' if lateral > 0 else 'left'
    elif abs(along) >= max(3, 1.25 * abs(lateral)):
        direction = 'long' if along > 0 else 'short'
    else:
        return evidence
    evidence['putt_miss_direction'] = _reading(direction, samples=len(settled))
    return evidence
