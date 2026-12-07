"""Visual motion evidence separating whole-scene motion from tracked ball candidates."""

import cv2
import numpy as np


class MotionEvidence:
    """Separate whole-scene animation from a tracked small bright ball candidate."""

    def __init__(self, before):
        self.previous = self.prepare(before)
        self.motion_frames = 0
        self.peak_change = 0.0
        self.tracks = []
        self.ball_track = False
        self.samples = 0

    @staticmethod
    def prepare(frame):
        h, w = frame.shape[:2]
        roi = frame[int(0.20 * h):int(0.90 * h), int(0.18 * w):int(0.86 * w)]
        return cv2.resize(roi, (480, 280))

    def update(self, frame):
        current = self.prepare(frame)
        delta = cv2.absdiff(current, self.previous)
        change = float((delta.max(axis=2) > 30).mean())
        self.peak_change = max(self.peak_change, change)
        self.motion_frames += int(change > 0.025)
        self.samples += 1
        hsv = cv2.cvtColor(current, cv2.COLOR_BGR2HSV)
        bright = cv2.inRange(hsv, (0, 0, 190), (179, 65, 255))
        moving = (delta.max(axis=2) > 20).astype(np.uint8) * 255
        mask = cv2.bitwise_and(bright, moving)
        n, _, stats, centres = cv2.connectedComponentsWithStats(mask)
        points = [
            tuple(centres[i])
            for i in range(1, n)
            if 2 <= stats[i, 4] <= 60
            and 1 <= stats[i, 2] <= 13
            and 1 <= stats[i, 3] <= 13
            and 0.35 <= stats[i, 2] / stats[i, 3] <= 2.8
        ]
        new = []
        for point in points[:40]:
            candidates = [t for t in self.tracks if 1 <= np.linalg.norm(np.asarray(point) - t[-1]) <= 45]
            path = (max(candidates, key=len) + [point]) if candidates else [point]
            new.append(path[-12:])
            if len(path) >= 4 and np.linalg.norm(np.asarray(path[-1]) - path[0]) > 12:
                self.ball_track = True
        self.tracks = new
        self.previous = current

    def report(self):
        return dict(
            scene_motion_observed=self.motion_frames >= 3,
            scene_motion_frames=self.motion_frames,
            peak_changed_fraction=round(self.peak_change, 4),
            samples=self.samples,
            moving_ball_candidate_tracked=self.ball_track,
            note='A bright candidate alone is not proof of a shot; require a stable game-state advance.',
        )
