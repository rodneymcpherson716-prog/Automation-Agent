"""Passive manual caddie with optional SQLite recording."""

import argparse
from importlib.util import find_spec
from pathlib import Path

from caddie.recommendation_engine import recommend_club
from database.database import DEFAULT_DATABASE, make_session_factory
from database.services import ShotService


def load_image(path):
    import cv2

    frame = cv2.imread(str(path))
    if frame is None:
        raise ValueError(f'Cannot read screenshot {path}')
    return frame


def capture_window():
    import execution_engine as live

    live.setup()
    window = live.find_target_window()
    if live.user32.GetForegroundWindow() != window:
        raise RuntimeError('Bring the visible target window to the foreground')
    with live.mss.MSS() as camera:
        return live.capture(camera, live.rect_of(window))


def read_shot(frame):
    import execution_engine as live

    live.setup()
    return live.shot_state(frame)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--image', type=Path)
    source.add_argument('--capture', action='store_true', help='read the foreground target window')
    parser.add_argument('--record', action='store_true', help='offer to save a played shot')
    parser.add_argument('--database', type=Path, default=DEFAULT_DATABASE)
    args = parser.parse_args(argv)
    if args.record and not (args.image or args.capture):
        parser.error('--record requires a shot screenshot or a live capture')

    try:
        if args.image or args.capture:
            state = read_shot(load_image(args.image) if args.image else capture_window())
        else:
            state = dict(distance=152, mode='FULL', unit='yd', wind=dict(mean_mph=10, screen_dy=1))
        recommendation = recommend_club(state)
        print(f"{recommendation['club']} ({recommendation['adjusted_distance_yards']:.1f} adjusted yd)")
        if args.record and input('Record a played shot? [y/N] ').strip().lower() == 'y':
            if find_spec('sqlalchemy') is None:
                raise RuntimeError('Install database/requirements.txt to record a shot')
            club = input('Actual club used > ').strip()
            if not club:
                raise ValueError('The actual club used is required')
            value = input('Actual power percent (blank if unknown) > ').strip()
            power = float(value) if value else None
            factory = make_session_factory(args.database)
            try:
                ShotService(factory).save_manual_shot(state, recommendation, {}, club_name=club,
                                                      power=power, artifact=args.image)
            finally:
                factory.kw['bind'].dispose()
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f'{exc}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
