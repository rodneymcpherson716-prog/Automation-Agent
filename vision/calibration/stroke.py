"""Passively record one manually performed stroke and accuracy click."""

import argparse
import json
import os
from pathlib import Path
import time

from automation_core import StrokeReference
from runtime_compat import resolve_calibration_path


def _save_new_recording(destination, data):
    StrokeReference.from_data(data)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, indent=2, allow_nan=False).encode('utf-8')
    fd = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        destination.unlink(missing_ok=True)
        raise


def record_stroke(controller, destination, countdown, timeout=30):
    if destination.exists():
        raise FileExistsError(f'A recording already exists at {destination}')
    controller.setup()
    print(f'Focus the target golf window within {countdown} seconds. F9 cancels.', flush=True)
    deadline = time.perf_counter() + countdown
    while time.perf_counter() < deadline:
        if controller.key_down(controller.F9):
            raise KeyboardInterrupt
        time.sleep(.02)

    hwnd = controller.find_target_window()
    print('Ready to calibrate automation. Focus the game window, then perform one manual swing or putt and its accuracy click.', flush=True)
    deadline = time.perf_counter() + timeout
    rect = None
    started = None
    previous_down = False
    ready_for_press = False
    releases = 0
    samples = []
    while time.perf_counter() < deadline:
        if controller.key_down(controller.F9):
            raise KeyboardInterrupt
        foreground = controller.user32.GetForegroundWindow() == hwnd
        if started is None and not foreground:
            ready_for_press = False
            time.sleep(.008)
            continue
        if started is not None and (not foreground or controller.rect_of(hwnd) != rect):
            raise RuntimeError('The target lost focus or changed size during the recording')
        down = controller.key_down(1)
        if started is None:
            if not down or not ready_for_press:
                ready_for_press = not down
                time.sleep(.008)
                continue
            rect = controller.rect_of(hwnd)
        x, y = controller.cursor()
        x = (x - rect['left']) / rect['width']
        y = (y - rect['top']) / rect['height']
        now = time.perf_counter()
        if started is None:
            ready_for_press = False
            if not (.17 <= x <= .89 and .93 <= y <= .985):
                time.sleep(.008)
                continue
            started = now
        samples.append(dict(t=now - started, x=x, y=y, down=down))
        if previous_down and not down:
            releases += 1
            if releases == 2:
                _save_new_recording(destination, dict(width=rect['width'], height=rect['height'],
                                                      samples=samples))
                return
        previous_down = down
        time.sleep(.008)
    raise RuntimeError('Timed out before a full manual stroke and accuracy click were observed')


def main(argv=None):
    import execution_engine as controller

    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[2]
    parser.add_argument('--output', type=Path, default=resolve_calibration_path(root, 'last_manual_stroke.json'))
    parser.add_argument('--countdown', type=int, default=8)
    parser.add_argument('--timeout', type=int, default=30, help='seconds to wait for a complete stroke')
    args = parser.parse_args(argv)
    if not 0 <= args.countdown <= 60:
        parser.error('countdown must be 0..60 seconds')
    if not 10 <= args.timeout <= 300:
        parser.error('timeout must be 10..300 seconds')
    try:
        record_stroke(controller, args.output, args.countdown, args.timeout)
    except KeyboardInterrupt:
        print('Recording stopped.')
        return 130
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f'Recording failed. {exc}\n')
    print(f'Validated manual stroke saved to {args.output}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
