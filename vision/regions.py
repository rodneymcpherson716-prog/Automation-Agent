"""Apply optional user-reviewed HUD regions with the existing defaults."""

from functools import lru_cache
from pathlib import Path

from runtime_compat import resolve_calibration_path
from vision.calibration.profile_manager import ProfileManager


ROOT = Path(__file__).resolve().parents[1]
HUD_GROUPS = {'wind': (.061, .063, .129, .100), 'club': (.073, .936, .172, .991)}


@lru_cache(maxsize=1)
def _profiles():
    return ProfileManager(resolve_calibration_path(ROOT, 'screen_regions.json')).load()


@lru_cache(maxsize=8)
def _regions(width, height):
    return ProfileManager.resolve(_profiles(), width, height)


def clear_region_cache():
    _profiles.cache_clear()
    _regions.cache_clear()


def selected_region(name, frame):
    height, width = frame.shape[:2]
    region = _regions(width, height).get(name)
    if region is not None and region.x + region.w <= width and region.y + region.h <= height:
        return region
    return None


def hud_crop(frame, name, default, crop):
    region = selected_region(name, frame)
    if region is None:
        return crop(frame, default)
    height, width = frame.shape[:2]
    group = HUD_GROUPS.get(name)
    if group is None:
        bounds = (
            max(0.0, min(1.0, region.x / width)),
            max(0.0, min(1.0, region.y / height)),
            max(0.0, min(1.0, (region.x + region.w) / width)),
            max(0.0, min(1.0, (region.y + region.h) / height)),
        )
        return crop(frame, bounds)
    x0, y0, x1, y1 = group
    left, top, right, bottom = default
    bounds = (
        max(0.0, min(1.0, (region.x + region.w * (left - x0) / (x1 - x0)) / width)),
        max(0.0, min(1.0, (region.y + region.h * (top - y0) / (y1 - y0)) / height)),
        max(0.0, min(1.0, (region.x + region.w * (right - x0) / (x1 - x0)) / width)),
        max(0.0, min(1.0, (region.y + region.h * (bottom - y0) / (y1 - y0)) / height)),
    )
    return crop(frame, bounds)
