"""Review and save HUD regions from a local screenshot."""

import argparse
from pathlib import Path

import cv2

from runtime_compat import resolve_calibration_path
from vision.calibration.profile_manager import ProfileManager, Region


REGIONS = ('distance', 'wind', 'club', 'spin')


def select_region(frame, name):
    title = f'Select {name}'
    x, y, width, height = cv2.selectROI(title, frame, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow(title)
    return Region(x, y, width, height) if width and height else None


def show_preview(frame, regions):
    preview = frame.copy()
    for name, region in regions.items():
        x, y = region.x, region.y
        cv2.rectangle(preview, (x, y), (x + region.w, y + region.h), (0, 255, 0), 2)
        cv2.putText(preview, name, (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                    .5, (0, 255, 0), 1)
    title = 'HUD calibration preview'
    cv2.imshow(title, preview)
    cv2.waitKey(0)
    cv2.destroyWindow(title)


def calibrate(frame, manager):
    height, width = frame.shape[:2]
    accepted = {}
    step = 0
    while True:
        if step < len(REGIONS):
            name = REGIONS[step]
            region = select_region(frame, name)
            action = input(f'{name} [a]ccept [r]etry [s]kip [u]ndo [x]restart [q]uit > ').strip().lower()
            if action == 'a' and region is not None:
                accepted[name] = region
                step += 1
            elif action == 's':
                step += 1
        else:
            action = input('[p]review [s]ave [u]ndo [x]restart [q]uit > ').strip().lower()
            if action in ('p', 's'):
                show_preview(frame, accepted)
                if action == 's' and input('Save reviewed regions? [y/N] ').strip().lower() == 'y':
                    manager.save(width, height, accepted)
                    return True
        if action == 'q':
            return False
        if action == 'x':
            accepted.clear()
            step = 0
        elif action == 'u' and step:
            step -= 1
            accepted.pop(REGIONS[step], None)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    root = Path(__file__).resolve().parents[2]
    parser.add_argument('--profile', type=Path,
                        default=resolve_calibration_path(root, 'screen_regions.json'))
    args = parser.parse_args(argv)
    frame = cv2.imread(str(args.image))
    if frame is None:
        parser.error(f'Could not read screenshot {args.image}')
    return 0 if calibrate(frame, ProfileManager(args.profile)) else 1


if __name__ == '__main__':
    raise SystemExit(main())
