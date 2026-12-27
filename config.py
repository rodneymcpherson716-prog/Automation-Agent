"""Environment-backed runtime configuration for player identity and display target."""

import os

DEFAULT_PLAYER = 'tigerwould52'
DEFAULT_DISPLAY_WIDTH = 1366
DEFAULT_DISPLAY_HEIGHT = 768
DEFAULT_DISPLAY_MONITOR = 2
DEFAULT_DISPLAY_FULLSCREEN = True
LEGACY_CALIBRATED_WIDTH = 1288
LEGACY_CALIBRATED_HEIGHT = 728
HD_CALIBRATED_WIDTH = 1920
HD_CALIBRATED_HEIGHT = 1080


def _positive_int(env_name, default):
    raw = os.environ.get(env_name, '').strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if value > 0 else default


def _bool_env(env_name, default):
    raw = os.environ.get(env_name, '').strip().lower()
    if raw in ('1', 'true', 'yes', 'on'):
        return True
    if raw in ('0', 'false', 'no', 'off'):
        return False
    return default


def get_player():
    """Return the configured lowercase player identity (defaulting to DEFAULT_PLAYER)."""
    value = os.environ.get('AUTOMATION_PLAYER', DEFAULT_PLAYER).strip().lower()
    return value or DEFAULT_PLAYER


def player_display_name(player=None):
    """Return a human-readable player display label."""
    name = (player if player is not None else get_player()).strip()
    return name.capitalize() if name else DEFAULT_PLAYER.capitalize()


def get_display_config():
    """Return the configured target display geometry (default: 1366x768 fullscreen on Monitor 2)."""
    width = _positive_int('AUTOMATION_DISPLAY_WIDTH', DEFAULT_DISPLAY_WIDTH)
    height = _positive_int('AUTOMATION_DISPLAY_HEIGHT', DEFAULT_DISPLAY_HEIGHT)
    monitor = _positive_int('AUTOMATION_DISPLAY_MONITOR', DEFAULT_DISPLAY_MONITOR)
    fullscreen = _bool_env('AUTOMATION_DISPLAY_FULLSCREEN', DEFAULT_DISPLAY_FULLSCREEN)
    return dict(
        width=width,
        height=height,
        resolution=(width, height),
        monitor=monitor,
        fullscreen=fullscreen,
    )


def supported_calibrated_dimensions():
    """Return known calibrated (width, height) geometries including 1288x728, 1920x1080, and configured display."""
    display = get_display_config()
    dims = [
        (LEGACY_CALIBRATED_WIDTH, LEGACY_CALIBRATED_HEIGHT),
        (HD_CALIBRATED_WIDTH, HD_CALIBRATED_HEIGHT),
    ]
    target = (display['width'], display['height'])
    if target not in dims:
        dims.append(target)
    return tuple(dims)


def is_supported_frame_size(width, height, *, tolerance=10):
    """True when (width, height) matches a supported calibrated geometry."""
    return any(
        abs(width - ref_w) <= tolerance and abs(height - ref_h) <= tolerance
        for ref_w, ref_h in supported_calibrated_dimensions()
    )


PLAYER = get_player()
DISPLAY = get_display_config()
TARGET_WIDTH = DISPLAY['width']
TARGET_HEIGHT = DISPLAY['height']
TARGET_RESOLUTION = DISPLAY['resolution']
TARGET_MONITOR = DISPLAY['monitor']
TARGET_FULLSCREEN = DISPLAY['fullscreen']
