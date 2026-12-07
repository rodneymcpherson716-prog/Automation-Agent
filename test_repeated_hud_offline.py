"""Offline repeat-swing checks. Never imports the live controller."""
import ast
import pathlib
import sys
import threading
import unittest

path = pathlib.Path(__file__).resolve().with_name("execution_engine.py")
tree = ast.parse(path.read_text(encoding="utf-8-sig"))
safety_class = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Safety")
run_hole = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_hole")
scope = {"threading": threading}
exec(compile(ast.Module(body=[safety_class], type_ignores=[]), str(path), "exec"), scope)

class RepeatSwingTests(unittest.TestCase):
    def setUp(self):
        self.guard = scope["Safety"](None, None)

    def test_same_stroke_after_interruption(self):
        state = {"hole": 1, "shot": 1, "distance": 282}
        self.guard.check_stroke_identity(state, reserve=True)
        state["distance"] = 281
        for reserve in (False, True):
            with self.assertRaises(RuntimeError):
                self.guard.check_stroke_identity(state, reserve=reserve)

    def test_new_stroke_and_new_hole(self):
        for hole, shot in ((1, 1), (1, 2), (2, 1)):
            self.guard.check_stroke_identity({"hole": hole, "shot": shot}, reserve=True)

    def test_missing_stroke(self):
        with self.assertRaises(RuntimeError):
            self.guard.check_stroke_identity({"hole": 1}, reserve=True)

    def test_controller_checks_before_input(self):
        calls = [n for n in ast.walk(run_hole) if isinstance(n, ast.Call)]
        def line(name, reserve=None):
            hits = [n for n in calls if ast.unparse(n.func) == name]
            if reserve is not None:
                hits = [n for n in hits if any(k.arg == "reserve" and
                        isinstance(k.value, ast.Constant) and k.value.value is True
                        for k in n.keywords) == reserve]
            self.assertEqual(len(hits), 1, name)
            return hits[0].lineno
        club_lines = [n.lineno for n in calls if ast.unparse(n.func) == "select_club"]
        self.assertTrue(club_lines, "No club-selection calls found")
        for club_line in club_lines:
            self.assertLess(line("safety.check_stroke_identity", False), club_line)
        self.assertLess(line("safety.check_stroke_identity", True), line("execute_stroke"))

if __name__ == "__main__":
    unittest.main(verbosity=2)
