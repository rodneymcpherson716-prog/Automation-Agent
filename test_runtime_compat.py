"""Offline regression checks for the runtime compatibility boundary."""

import ast
from pathlib import Path
import tempfile
import unittest

from game_state import GamePolicy, turn_permission
from runtime_compat import (
    CALIBRATION_DIR, CAPTION_ACTIVATION_EVENT, FOCUS_LOST, FORMAT_LAYOUT_UNCALIBRATED,
    LEGACY_CALIBRATION_DIR, LEGACY_RUNTIME_DATA_DIR, OBSERVER_THREAD_NAME,
    RUNTIME_DATA_DIR, STOP_MONITOR_THREAD_NAME, TARGET_WINDOW_TITLE, TEAM_HUD_READER_ID,
    canonical_runtime_name, diagnostic_text, expose_legacy_names, is_target_window,
    related_calibration_path, resolve_calibration_path, resolve_runtime_data_path,
)
from terrain_recording import ManualBunkerStore


def _expression(source):
    return ast.parse(source, mode='eval').body


def normalize_runtime_ast(tree, *, renamed_archive=False):
    """Normalize only reviewed compatibility substitutions for historical comparisons."""
    constants = {
        'CAPTION_ACTIVATION_EVENT': CAPTION_ACTIVATION_EVENT,
        'FOCUS_LOST': FOCUS_LOST,
        'FORMAT_LAYOUT_UNCALIBRATED': FORMAT_LAYOUT_UNCALIBRATED,
        'OBSERVER_THREAD_NAME': OBSERVER_THREAD_NAME,
        'STOP_MONITOR_THREAD_NAME': STOP_MONITOR_THREAD_NAME,
        'TEAM_HUD_READER_ID': TEAM_HUD_READER_ID,
    }
    expressions = {
        f'title.value.strip().lower() == {TARGET_WINDOW_TITLE.lower()!r}':
            'is_target_window(title.value)',
        'title.value.strip().lower() == TARGET_WINDOW_TITLE.lower()':
            'is_target_window(title.value)',
        "related_calibration_path(path, 'bunker_reference_manual.json')":
            "Path(path).parent / 'bunker_reference_manual.json'",
        'resolve_runtime_data_path(self.root, DATABASE.name)': 'self.root / DATABASE',
    }
    compatible_imports = constants.keys() | {
        'related_calibration_path', 'resolve_calibration_path', 'resolve_runtime_data_path',
    }
    runtime_labels = {CAPTION_ACTIVATION_EVENT, OBSERVER_THREAD_NAME, STOP_MONITOR_THREAD_NAME}
    legacy_brand = TARGET_WINDOW_TITLE.split()[0]

    def original_archive_spelling(value):
        return (value.replace('AUTOMATION', legacy_brand)
                     .replace('Automation', legacy_brand)
                     .replace('automation', legacy_brand.lower()))

    def canonical_name(name):
        if renamed_archive:
            original = original_archive_spelling(name)
            canonical = canonical_runtime_name(original)
            if canonical != original:
                return canonical
        return canonical_runtime_name(name)

    class BackwardComparison(ast.NodeTransformer):
        def visit(self, node):
            if isinstance(node, (ast.Call, ast.Compare)):
                replacement = expressions.get(ast.unparse(node))
                if replacement is not None:
                    return _expression(replacement)
            return super().visit(node)

        def visit_Constant(self, node):
            if isinstance(node.value, str):
                node.value = diagnostic_text(node.value)
                if renamed_archive:
                    original = original_archive_spelling(node.value)
                    diagnostic = diagnostic_text(original)
                    if diagnostic != original or original in runtime_labels:
                        node.value = diagnostic
            return node

        def visit_Name(self, node):
            if isinstance(node.ctx, ast.Load) and node.id in constants:
                return ast.Constant(value=constants[node.id])
            node.id = canonical_name(node.id)
            return node

        def visit_Attribute(self, node):
            node.attr = canonical_name(node.attr)
            return self.generic_visit(node)

        def visit_FunctionDef(self, node):
            node.name = canonical_name(node.name)
            return self.generic_visit(node)

        def visit_ImportFrom(self, node):
            if (node.module == 'runtime_compat' and node.level == 0
                    and all(alias.asname is None and alias.name in compatible_imports
                            for alias in node.names)):
                return None
            return node

    return BackwardComparison().visit(tree)


class RuntimeCompatibilityTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def write(self, directory, relative, data=b'{}'):
        path = self.root / directory / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def test_neutral_calibration_path_wins_without_changing_legacy_data(self):
        name = 'game_policy.json'
        old_bytes = b'{"schema": 1, "concession_max_feet": 3.5}'
        old = self.write(LEGACY_CALIBRATION_DIR, name, old_bytes)
        primary = self.write(CALIBRATION_DIR, name, b'{"schema": 1, "concession_max_feet": 1.5}')
        self.assertEqual(resolve_calibration_path(self.root, name), primary)
        self.assertEqual(GamePolicy.load(resolve_calibration_path(self.root, name)).concession_max_feet, 1.5)
        self.assertEqual(old.read_bytes(), old_bytes)

    def test_legacy_policy_fallback_reads_original_and_does_not_create_primary(self):
        name = 'game_policy.json'
        original = b'\xef\xbb\xbf{"schema": 1, "concession_max_feet": 3.5}'
        old = self.write(LEGACY_CALIBRATION_DIR, name, original)
        selected = resolve_calibration_path(self.root, name)
        self.assertEqual(selected, old)
        self.assertEqual(GamePolicy.load(selected).concession_max_feet, 3.5)
        self.assertEqual(GamePolicy.load(selected, override=1).concession_max_feet, 1.0)
        self.assertEqual(old.read_bytes(), original)
        self.assertFalse((self.root / CALIBRATION_DIR).exists())

    def test_companion_reference_can_fall_back_independently(self):
        observations = self.write(CALIBRATION_DIR, 'power_observations.json')
        reference = self.write(LEGACY_CALIBRATION_DIR, 'bunker_reference_manual.json')
        self.assertEqual(related_calibration_path(observations, reference.name), reference)
        custom = self.root / 'custom' / observations.name
        self.assertEqual(related_calibration_path(custom, reference.name), custom.parent / reference.name)

    def test_runtime_data_uses_existing_artifact_or_neutral_destination(self):
        name = 'shots.sqlite3'
        directory = self.root / RUNTIME_DATA_DIR
        self.assertEqual(resolve_runtime_data_path(self.root, name), directory / name)
        self.assertFalse(directory.exists())
        old = self.write(LEGACY_RUNTIME_DATA_DIR, name)
        self.assertEqual(resolve_runtime_data_path(self.root, name), old)
        primary = self.write(RUNTIME_DATA_DIR, name)
        self.assertEqual(resolve_runtime_data_path(self.root, name), primary)
        self.assertTrue(old.is_file())

    def test_manual_recording_keeps_legacy_store_and_pending_journal_together(self):
        original = b'{"schema": 1, "status": "awaiting_after"}'
        pending = self.write(LEGACY_CALIBRATION_DIR, 'manual_bunker/pending.json', original)
        store = ManualBunkerStore(self.root)
        self.assertEqual(store.folder, pending.parent)
        self.assertEqual(store.pending()['status'], 'awaiting_after')
        self.assertEqual(pending.read_bytes(), original)
        self.assertFalse((self.root / CALIBRATION_DIR).exists())

    def test_title_matching_is_exact_case_insensitive_and_optionally_padded(self):
        self.assertTrue(is_target_window(TARGET_WINDOW_TITLE))
        self.assertTrue(is_target_window('  ' + TARGET_WINDOW_TITLE.upper() + '  '))
        self.assertFalse(is_target_window(' ' + TARGET_WINDOW_TITLE, strip=False))
        self.assertFalse(is_target_window(TARGET_WINDOW_TITLE + ' - browser'))
        self.assertFalse(is_target_window('application window'))

    def test_legacy_exports_resolve_to_the_current_callables(self):
        target = lambda: None
        namespace = {'find_target_window': target}
        expose_legacy_names(namespace, 'find_target_window')
        aliases = [name for name in namespace if name != 'find_target_window']
        self.assertTrue(aliases)
        for name in aliases:
            self.assertEqual(canonical_runtime_name(name), 'find_target_window')
            self.assertIs(namespace[name], target)

    def test_diagnostics_translate_historical_text_and_new_policy_is_neutral(self):
        historical_focus = f'{TARGET_WINDOW_TITLE.split()[0]} lost focus'
        self.assertEqual(diagnostic_text(historical_focus), FOCUS_LOST)
        historical_window_count = f'Expected exactly one visible {TARGET_WINDOW_TITLE} window; found 2'
        self.assertEqual(diagnostic_text(historical_window_count),
                         'Expected exactly one visible target application window. Found 2')
        self.assertEqual(diagnostic_text('F9 emergency stop'), 'F9 emergency stop')
        decision = turn_permission({}, 0)
        self.assertFalse(decision['allowed'])
        self.assertIn(FORMAT_LAYOUT_UNCALIBRATED, decision['reasons'])
        self.assertNotIn(TARGET_WINDOW_TITLE.split()[0].lower(), ' '.join(decision['reasons']).lower())


if __name__ == '__main__':
    unittest.main()
