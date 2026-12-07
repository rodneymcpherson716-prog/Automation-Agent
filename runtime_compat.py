"""Compatibility contracts for application detection, data, and diagnostics."""

from pathlib import Path


# The application title and older serialized names use the initials of World Golf Tour.
_LEGACY_BRAND = ''.join(word[0] for word in 'World Golf Tour'.split())
_LEGACY_PREFIX = _LEGACY_BRAND.lower()

TARGET_WINDOW_TITLE = f'{_LEGACY_BRAND} Golf'
CALIBRATION_DIR = Path('calibration')
LEGACY_CALIBRATION_DIR = Path(f'{_LEGACY_PREFIX}_calibration')
RUNTIME_DATA_DIR = Path('runtime_data')
LEGACY_RUNTIME_DATA_DIR = Path(f'{_LEGACY_PREFIX}_shot_logs')

TEAM_HUD_READER_ID = f'{_LEGACY_PREFIX}_team_hud_v1'
BASELINE_MODEL_ID = f'{_LEGACY_PREFIX}-range-conditions-forward-v1'
WAITING_FOR_TARGET_STATUS = f'WAITING_FOR_{_LEGACY_BRAND}'
CAPTION_ACTIVATION_EVENT = f'{_LEGACY_PREFIX}_titlebar_activation'
OBSERVER_THREAD_NAME = f'{_LEGACY_BRAND}-MSS-observer'
STOP_MONITOR_THREAD_NAME = f'{_LEGACY_BRAND}-F9-stop'
PUTT_READER_MODULE_ID = f'{_LEGACY_PREFIX}_putt_reader_v16'

HISTORICAL_CONTROLLER = f'{_LEGACY_PREFIX}_one_hole_v48.py'
PRE_TURN_CONTROLLER = 'automation_one_hole_v48_backup_nov10.py'
LEGACY_SHOT_STATS_HEADER = f'{_LEGACY_BRAND} SHOT STATS'
HISTORICAL_CORE = f'{_LEGACY_PREFIX}_core'
HISTORICAL_CONTEXT = f'{_LEGACY_PREFIX}_context'
HISTORICAL_OBSERVATION = f'{_LEGACY_PREFIX}_observation'
HISTORICAL_TERRAIN = f'{_LEGACY_PREFIX}_bunker'
HISTORICAL_WIND_EVIDENCE = f'{_LEGACY_PREFIX}_wind_evidence'
HISTORICAL_LEARNING = f'{_LEGACY_PREFIX}_learning'
HISTORICAL_LEARNING_DATA = f'{_LEGACY_PREFIX}_learning_data'

FOCUS_LOST = 'Target application lost focus'
FORMAT_LAYOUT_UNCALIBRATED = 'Target application format/turn layout not calibrated'
_LEGACY_WINDOW_COUNT_PREFIX = f'Expected exactly one visible {TARGET_WINDOW_TITLE} window; found '
_WINDOW_COUNT_PREFIX = 'Expected exactly one visible target application window. Found '
_LEGACY_DIAGNOSTICS = {
    f'Live {_LEGACY_BRAND} controller requires Windows': 'The live controller requires Windows',
    f'Cannot read {_LEGACY_BRAND} window geometry': 'Cannot read the target application window geometry',
    f'{_LEGACY_BRAND} window is too small for verified input': 'Target application window is too small for verified input',
    f'Left button already held; cannot activate {_LEGACY_BRAND} safely':
        'The left button is already held. Activation cannot proceed safely',
    f'Visible {_LEGACY_BRAND} title bar not verified; no activation click':
        'Target application title bar visibility could not be verified. Activation click skipped',
    f'{_LEGACY_BRAND} caption geometry not verified; no activation click':
        'Target application title bar geometry could not be verified. Activation click skipped',
    f'Another window covers the {_LEGACY_BRAND} title bar; no activation click':
        'Another window covers the target application title bar. Activation click skipped',
    f'{_LEGACY_BRAND} caption changed before activation; no click':
        'Target application title bar changed before activation. Click skipped',
    f'{_LEGACY_BRAND} window geometry changed during activation; no swing':
        'Target application window geometry changed during activation. Swing skipped',
    f'{_LEGACY_BRAND} is minimized; foreground input cannot be verified':
        'The target application is minimized. Foreground input cannot be verified',
    f'Windows did not give {_LEGACY_BRAND} foreground focus after caption activation; no swing sent':
        'Windows did not give the target application focus after title bar activation. Swing skipped',
    f'{_LEGACY_BRAND} lost focus': FOCUS_LOST,
    f'Raise {_LEGACY_BRAND}, falling back to one verified native caption click.':
        'Raise the target application, falling back to one verified native caption click.',
    f'{_LEGACY_BRAND} moved or resized': 'Target application window moved or resized',
    f'Concession control is outside the captured {_LEGACY_BRAND} window':
        'Concession control is outside the captured target application window',
    f'{_LEGACY_BRAND} format/turn layout not calibrated': FORMAT_LAYOUT_UNCALIBRATED,
    f'roster size disagrees with {_LEGACY_BRAND} format rules': 'Roster size disagrees with target application format rules',
    f'{_LEGACY_BRAND} concession/turn layout not calibrated': 'Target application concession/turn layout not calibrated',
}

# Retain previous import names for scripts that call the standalone controllers.
_LEGACY_NAMES = {
    f'find_{_LEGACY_PREFIX}': 'find_target_window',
    f'find_{_LEGACY_PREFIX}_window': 'find_target_window',
    f'_find_{_LEGACY_PREFIX}_window': '_find_target_window',
    f'get_{_LEGACY_PREFIX}_window': 'get_target_window',
    f'capture_{_LEGACY_PREFIX}': 'capture_target_window',
    f'point_in_{_LEGACY_PREFIX}': 'point_in_target_window',
    f'click_{_LEGACY_PREFIX}_titlebar': 'click_target_titlebar',
    f'activate_{_LEGACY_PREFIX}': 'activate_target_window',
    f'{_LEGACY_BRAND}Overlay': 'TargetOverlay',
    f'move_near_{_LEGACY_PREFIX}': 'move_near_target',
}


def canonical_runtime_name(name):
    """Return the current spelling of a preserved compatibility export."""
    return _LEGACY_NAMES.get(name, name)


def expose_legacy_names(namespace, *exports):
    """Bind historical entry-point names to a module's current exports."""
    for old, current in _LEGACY_NAMES.items():
        if current in exports:
            namespace[old] = namespace[current]
    if 'TargetOverlay' in exports:
        overlay = namespace['TargetOverlay']
        if hasattr(overlay, 'move_near_target'):
            setattr(overlay, f'move_near_{_LEGACY_PREFIX}', overlay.move_near_target)


def diagnostic_text(message):
    """Translate known legacy messages while leaving unrelated text intact."""
    if message.startswith(_LEGACY_WINDOW_COUNT_PREFIX):
        return _WINDOW_COUNT_PREFIX + message[len(_LEGACY_WINDOW_COUNT_PREFIX):]
    return _LEGACY_DIAGNOSTICS.get(message, message)


def is_target_window(title, *, strip=True):
    """Match the exact supported title, ignoring case and optional padding."""
    if strip:
        title = title.strip()
    return title.lower() == TARGET_WINDOW_TITLE.lower()


def _safe_join(base, relative):
    base_resolved = Path(base).resolve()
    if relative.is_absolute():
        raise ValueError(f'Path must be relative: {relative}')
    target = (base_resolved / relative).resolve()
    if not target.is_relative_to(base_resolved):
        raise ValueError(f'Path escapes base directory: {relative}')
    return Path(base) / relative


def _preferred_path(root, primary_dir, legacy_dir, parts):
    relative = Path(*parts)
    root = Path(root)
    primary = _safe_join(root / primary_dir, relative)
    if primary.exists():
        return primary
    legacy = _safe_join(root / legacy_dir, relative)
    return legacy if legacy.exists() else primary


def resolve_calibration_path(root, *parts):
    """Use the existing calibration artifact, or the neutral path for new data."""
    return _preferred_path(root, CALIBRATION_DIR, LEGACY_CALIBRATION_DIR, parts)


def resolve_runtime_data_path(root, *parts):
    """Select an existing runtime artifact without moving or copying it."""
    return _preferred_path(root, RUNTIME_DATA_DIR, LEGACY_RUNTIME_DATA_DIR, parts)


def related_calibration_path(path, filename):
    """Resolve a companion artifact even when it is stored in the other layout."""
    folder = Path(path).parent
    if Path(folder.name) in (CALIBRATION_DIR, LEGACY_CALIBRATION_DIR):
        return resolve_calibration_path(folder.parent, filename)
    return _safe_join(folder, Path(filename))
