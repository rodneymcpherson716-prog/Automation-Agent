# Contributing

Use Python 3.11 or later. The [README](README.md) has a standard-library demo and Windows controller setup. The [controlled test guide](AUTOMATION_CONTROLLED_TEST.md) covers live calibration.

## Coding standards

- Follow the existing module boundaries. Keep hardware I/O in the controller and telemetry analysis usable from saved files.
- Use descriptive names and include units in field names or in a companion unit field. Preserve unknown observations and record the evidence used to classify them.
- Use synthetic or reviewed fixtures for regression tests. Keep personal screenshots, runtime logs, and generated databases out of test submissions.
- Keep logging and persistence outside the release and accuracy input sequence. Preserve the existing turn and focus guards when changing live code.

## Testing

Run the focused tests from the repository root.

~~~powershell
python -B -m unittest -v test_telemetry
~~~

For a guarded controller and telemetry regression run, install the controller dependencies and run the following command.

~~~powershell
python -B run_offline_tests.py test_shot_pipeline test_calibration_profiles test_shot_capture test_runtime_compat test_telemetry test_database_transactions test_recommendations test_putt_evidence
~~~

Full discovery exercises the manual caddie, relational database services, and saved gameplay replays under `automation_debug/`. Tests with explicit historical calibration prerequisites report a skip when those files are unavailable. Synthetic test recordings stay under `fixtures/` and are only injected by tests.

~~~powershell
python -B run_offline_tests.py
~~~

Install `requirements-dev.txt` to measure coverage with the checked-in branch configuration. The guarded runner keeps native capture and input blocked during a coverage run.

~~~powershell
python -m pip install -r requirements-dev.txt
python -m coverage run run_offline_tests.py
python -m coverage report
~~~

The proposed telemetry target is 90% line coverage. Set a project-wide target after measuring the full suite. Changes to the audit or report logic should verify replay idempotence, unknown outcomes, and the make-rate denominator.

## Branches and commits

- Use `feature/`, `fix/`, or `docs/` followed by a short description, such as `feature/putt-outcomes`.
- Write imperative commit subjects, such as `Record blocked shot decisions`.
- In a pull request, describe the behavior, the evidence used to verify it, and any setup or fixture changes.
