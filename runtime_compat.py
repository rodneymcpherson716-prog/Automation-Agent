"""Compatibility contracts for application detection, data, and diagnostics."""

from pathlib import Path


TARGET_WINDOW_TITLE = 'WGT Golf'
CALIBRATION_DIR = Path('calibration')
LEGACY_CALIBRATION_DIR = Path('wgt_calibration')
RUNTIME_DATA_DIR = Path('runtime_data')
LEGACY_RUNTIME_DATA_DIR = Path('wgt_shot_logs')

TEAM_HUD_READER_ID = 'wgt_team_hud_v1'
BASELINE_MODEL_ID = 'wgt-range-conditions-forward-v1'
WAITING_FOR_TARGET_STATUS = 'WAITING_FOR_WGT'
CAPTION_ACTIVATION_EVENT = 'wgt_titlebar_activation'
OBSERVER_THREAD_NAME = 'WGT-MSS-observer'
STOP_MONITOR_THREAD_NAME = 'WGT-F9-stop'
PUTT_READER_MODULE_ID = 'wgt_putt_reader_v16'

HISTORICAL_CONTROLLER = 'wgt_one_hole_v48.py'
PRE_TURN_CONTROLLER = 'wgt_one_hole_v48_backup_nov10.py'
LEGACY_SHOT_STATS_HEADER = 'WGT SHOT STATS'
HISTORICAL_CORE = 'wgt_core'
HISTORICAL_CONTEXT = 'wgt_context'
HISTORICAL_OBSERVATION = 'wgt_observation'
HISTORICAL_TERRAIN = 'wgt_bunker'
HISTORICAL_WIND_EVIDENCE = 'wgt_wind_evidence'
HISTORICAL_LEARNING = 'wgt_learning'
HISTORICAL_LEARNING_DATA = 'wgt_learning_data'

FOCUS_LOST = 'Target application lost focus'
FORMAT_LAYOUT_UNCALIBRATED = 'Target application format/turn layout not calibrated'
_LEGACY_WINDOW_COUNT_PREFIX = 'Expected exactly one visible WGT Golf window; found '
_WINDOW_COUNT_PREFIX = 'Expected exactly one visible target application window. Found '
_LEGACY_DIAGNOSTICS = {
    'Live WGT controller requires Windows': 'The live controller requires Windows',
    'Cannot read WGT window geometry': 'Cannot read the target application window geometry',
    'WGT window is too small for verified input': 'Target application window is too small for verified input',
    'Left button already held; cannot activate WGT safely':
        'The left button is already held. Activation cannot proceed safely',
    'Visible WGT title bar not verified; no activation click':
        'Target application title bar visibility could not be verified. Activation click skipped',
    'WGT caption geometry not verified; no activation click':
        'Target application title bar geometry could not be verified. Activation click skipped',
    'Another window covers the WGT title bar; no activation click':
        'Another window covers the target application title bar. Activation click skipped',
    'WGT caption changed before activation; no click':
        'Target application title bar changed before activation. Click skipped',
    'WGT window geometry changed during activation; no swing':
        'Target application window geometry changed during activation. Swing skipped',
    'WGT is minimized; foreground input cannot be verified':
        'The target application is minimized. Foreground input cannot be verified',
    'Windows did not give WGT foreground focus after caption activation; no swing sent':
        'Windows did not give the target application focus after title bar activation. Swing skipped',
    'WGT lost focus': FOCUS_LOST,
    'Raise WGT, falling back to one verified native caption click.':
        'Raise the target application, falling back to one verified native caption click.',
    'WGT moved or resized': 'Target application window moved or resized',
    'Concession control is outside the captured WGT window':
        'Concession control is outside the captured target application window',
    'WGT format/turn layout not calibrated': FORMAT_LAYOUT_UNCALIBRATED,
    'roster size disagrees with WGT format rules': 'Roster size disagrees with target application format rules',
    'WGT concession/turn layout not calibrated': 'Target application concession/turn layout not calibrated',
}

# Retain previous import names for scripts that call the standalone controllers.
_LEGACY_NAMES = {
    'find_wgt': 'find_target_window',
    'find_wgt_window': 'find_target_window',
    '_find_wgt_window': '_find_target_window',
    'get_wgt_window': 'get_target_window',
    'capture_wgt': 'capture_target_window',
    'point_in_wgt': 'point_in_target_window',
    'click_wgt_titlebar': 'click_target_titlebar',
    'activate_wgt': 'activate_target_window',
    'WGTOverlay': 'TargetOverlay',
    'move_near_wgt': 'move_near_target',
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
            setattr(overlay, 'move_near_wgt', overlay.move_near_target)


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


def _preferred_path(root, primary_dir, legacy_dir, parts):
    relative = Path(*parts)
    root = Path(root)
    primary = root / primary_dir / relative
    if primary.exists():
        return primary
    legacy = root / legacy_dir / relative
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
    return folder / filename
