"""Retry observation during a nine-hole run while keeping input separate."""

import time

import mss
from mss.exception import ScreenShotError
import numpy as np


MAX_RECOVERY_SECONDS = 180
STUCK_RETRY_SECONDS = 10
POST_RECOVERY_WATCHDOG_SECONDS = 15
MAX_UNRESOLVED_STATE_RETRIES = 1


class UnresolvedObservation(RuntimeError):
    """No usable state was recovered within the bounded observation window."""


def observation_windows(safety, timeout, reason, *, started=None, progress=None):
    """Refresh stalled observations and bound the stage without repeating input."""
    started = time.perf_counter() if started is None else started
    complete_round = getattr(safety, 'complete_round', False) is True
    hard_deadline = started + (MAX_RECOVERY_SECONDS if complete_round else timeout)
    retry_interval = min(timeout, STUCK_RETRY_SECONDS) if complete_round else timeout
    deadline = min(started + retry_interval, hard_deadline)
    recovery_stage = 0
    progress_marker = progress() if progress is not None else None
    while True:
        now = time.perf_counter()
        if progress is not None:
            current_progress = progress()
            if current_progress != progress_marker:
                progress_marker = current_progress
                recovery_stage = 0
                deadline = min(now + retry_interval, hard_deadline)
        if now >= hard_deadline and complete_round:
            raise UnresolvedObservation(
                f'{reason}; no stable state within {hard_deadline-started:g} seconds')
        if now < deadline:
            yield False
            continue
        if not complete_round:
            return
        if recovery_stage < 3:
            attempt = recovery_stage + 1
            print(f'STUCK: {reason}; vision recovery attempt {attempt}/3.', flush=True)
            safety.recover_vision(reason)
            recovery_stage = attempt
            if attempt == 3:
                print(f'{reason}. Restarting observation without repeating input.', flush=True)
                deadline = min(
                    time.perf_counter() + POST_RECOVERY_WATCHDOG_SECONDS,
                    hard_deadline,
                )
            else:
                deadline = min(time.perf_counter() + STUCK_RETRY_SECONDS, hard_deadline)
            yield True
        else:
            message = (f'{reason}; unresolved after three recovery attempts and '
                       f'{POST_RECOVERY_WATCHDOG_SECONDS} seconds without progress')
            print(f'UNRESOLVED: {message}. No input sent.', flush=True)
            raise UnresolvedObservation(message)


class RoundCapture:
    """Reopen a failed capture session between strokes and retry fresh frames."""

    def __init__(self, safety):
        self.safety = safety
        self.source = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if self.source is not None:
            source, self.source = self.source, None
            source.close()

    def grab(self, rect):
        started = time.perf_counter()
        while True:
            self.safety.check()
            try:
                if self.source is None:
                    self.source = mss.MSS()
                pixels = self.source.grab(rect)
                colors = np.asarray(pixels)
                if colors.ndim != 3 or colors.shape[2] < 3 or not colors[:, :, :3].any():
                    raise ScreenShotError('Game capture is blank')
                return pixels
            except (ScreenShotError, OSError) as exc:
                if self.safety.stroke_in_progress:
                    raise
                try:
                    self.close()
                except (ScreenShotError, OSError):
                    pass  # The failed handle has already been discarded.
                if time.perf_counter() - started >= MAX_RECOVERY_SECONDS:
                    raise RuntimeError(
                        f'Game capture unavailable for {MAX_RECOVERY_SECONDS} seconds; no input sent'
                    ) from exc
                self.safety.recover_vision('Game capture unavailable')
                self.safety.wait(1)
