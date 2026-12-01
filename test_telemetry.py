"""Exercise replay, exports and putting evidence without importing the controller."""

from contextlib import closing, redirect_stdout
import csv
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
import io
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import create_autospec

from shot_store import record_capture
from telemetry import (DecisionTelemetry, ExecutionTelemetry, PuttTelemetry, ShotTelemetry,
                       SQLiteTelemetryRecorder, TelemetryAnalytics, TelemetryEvent,
                       TelemetryExporter, TelemetryRepository)
from telemetry.__main__ import main
from telemetry.analytics import summarize
from telemetry.audit import decision_events, index_run, open_readonly, replay
from telemetry.putts import putt_report


FIXTURES = Path(__file__).resolve().parent / 'fixtures' / 'telemetry_demo'
STAMP = '2026-11-28T14:07:00-06:00'


class TelemetryTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.database = self.root / 'shots.sqlite3'

    def read(self, report, run_id=None):
        with closing(open_readonly(self.database)) as connection:
            return report(connection, run_id)

    def test_replay_is_idempotent_and_retains_stop_reasons(self):
        first = replay(self.database, FIXTURES)
        repository = TelemetryRepository(self.database)
        typed = repository.list_events()
        self.assertEqual({event.event_type for event in typed}, {'decision', 'execution', 'putt', 'shot'})
        second = replay(self.database, FIXTURES)
        self.assertEqual(repository.list_events(), typed)
        for table in ('shots', 'events'):
            self.assertGreater(first[table]['inserted'], 0)
            self.assertEqual(second[table], dict(inserted=0, already_present=first[table]['inserted'], skipped=0))
        blocked = self.read(decision_events, 'demo-blocked')
        self.assertEqual([event['stage'] for event in blocked], ['started', 'blocked'])
        self.assertIn('requires calibration', blocked[-1]['details']['reason'])
        self.assertEqual(blocked[-1]['details']['lie'], 'BUNKER')
        events = self.read(decision_events, 'demo-round')
        self.assertEqual(events[-1]['stage'], 'unverified')
        self.assertEqual(events[-1]['shot_id'], 'demo-round:hole_08_2')
        self.assertIn('Could not verify', events[-1]['details']['reason'])

    def test_attempt_blocked_before_planning_and_partial_log_recovery(self):
        run = self.root / 'preflight'
        run.mkdir()
        events = [
            json.dumps(dict(time=STAMP, event='shot_attempt_started', shot_id='preflight:1')),
            json.dumps(dict(time=STAMP, event='shot_planned', shot_id='other-run:1')),
            json.dumps(dict(time=STAMP, event='session_closed', status='stopped_unverified',
                            reason='Readiness expired')),
            '{"unfinished":',
        ]
        (run / 'events.jsonl').write_text('\n'.join(events), encoding='utf-8')
        self.assertEqual(index_run(self.database, run), dict(inserted=2, already_present=0, skipped=2))
        blocked = self.read(decision_events)[-1]
        self.assertEqual((blocked['event_line'], blocked['stage']), (3, 'blocked'))
        self.assertEqual(blocked['details']['reason'], 'Readiness expired')
        self.assertEqual(self.read(putt_report)['attempts'], 0)

    def test_putt_rates_only_use_verified_outcomes(self):
        replay(self.database, FIXTURES)
        report = self.read(putt_report, 'demo-round')
        self.assertEqual(report['attempts'], 3)
        bands = [(band['center_ft'], band['verified_samples'], band['unknown'], band['make_rate'])
                 for band in report['distance_bands']]
        self.assertEqual(bands, [(5, 1, 0, 1.0), (10, 1, 0, 0.0), (20, 0, 1, None)])
        self.assertEqual(report['miss_directions'], dict(left=1, right=0, short=0, long=0, unknown=0))
        holed, missed, unknown = report['putts']
        self.assertEqual((holed['result'], holed['remaining_distance']), ('holed', None))
        self.assertEqual((missed['break_direction'], missed['miss_direction']), ('right', 'left'))
        self.assertEqual((unknown['result'], unknown['observed_power_fraction']), ('unknown', 0.75))

    def test_generic_completion_and_unverified_direction_are_not_inferred(self):
        run = FIXTURES / 'demo-round'
        completed = run / 'hole_07_shot_01_capture.json'
        capture = json.loads(completed.read_text(encoding='utf-8'))
        del capture['after']['putt_completion_evidence']
        record_capture(self.database, completed, capture)
        missed = run / 'hole_08_shot_01_capture.json'
        capture = json.loads(missed.read_text(encoding='utf-8'))
        capture['after']['putt_miss_direction']['verified'] = False
        record_capture(self.database, missed, capture)

        report = self.read(putt_report)
        self.assertEqual([row['result'] for row in report['putts']], ['unknown', 'missed'])
        self.assertEqual(report['miss_directions']['unknown'], 1)
        self.assertEqual(report['miss_directions']['left'], 0)

    def test_cli_exports_filter_runs_and_preserve_database_bytes(self):
        replay(self.database, FIXTURES)
        before = self.database.read_bytes()
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(['--database', str(self.database), 'audit',
                                   '--run-id', 'demo-blocked', '--format', 'csv']), 0)
        rows = list(csv.DictReader(io.StringIO(output.getvalue())))
        self.assertEqual([row['stage'] for row in rows], ['started', 'blocked'])
        self.assertEqual(json.loads(rows[1]['details'])['selected_club'], 'SW')
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(['--database', str(self.database), 'putts',
                                   '--run-id', 'demo-round']), 0)
        self.assertEqual(json.loads(output.getvalue())['attempts'], 3)
        self.assertEqual(self.database.read_bytes(), before)

    def test_recorder_round_trips_each_type_and_keeps_unknown_outcomes(self):
        repository = TelemetryRepository(self.database)
        recorder = SQLiteTelemetryRecorder(repository)
        self.assertIs(recorder.repository, repository)
        timestamp = datetime(2026, 11, 28, 14, 0, tzinfo=timezone(timedelta(hours=-6)))
        shot = ShotTelemetry(round_id='round-001', shot_id='s1', hole_number=5, club='7I',
                             distance_yards=162.3, power_pct=95, result_distance_remaining=14.2,
                             timestamp=timestamp)
        putt = PuttTelemetry(round_id='round-001', putt_id='p1', hole_number=5, putt_length_ft=10,
                             made=False, miss_direction='short', planned_power_pct=35)
        decision = DecisionTelemetry(decision_id='d1', round_id='round-001', shot_id='s1',
                                     recommendation_type='shot_plan', inputs={'lie': 'fairway'},
                                     recommendation={'club': '7I', 'power': 95}, confidence=.9)
        execution = ExecutionTelemetry(execution_id='e1', round_id='round-001', shot_id='s1',
                                       action_name='execute_shot', duration_seconds=12.5,
                                       completed=True, retry_count=0)
        self.assertIs(shot.timestamp.tzinfo, UTC)
        self.assertEqual(shot.timestamp.hour, 20)
        for method, event in [(recorder.record_shot, shot), (recorder.record_putt, putt),
                              (recorder.record_decision, decision), (recorder.record_execution, execution)]:
            self.assertTrue(method(event))
            self.assertFalse(method(event))
        events = recorder.repository.list_events(round_id='round-001')
        self.assertCountEqual(events, [shot, putt, decision, execution])
        self.assertEqual(recorder.repository.list_events(event_type='decision'), [decision])
        report = summarize(events)
        self.assertIsNone(report['shots_by_club']['7I']['success_rate'])
        self.assertEqual(report['shots_by_club']['7I']['average_remaining_ft'], 14.2)
        self.assertEqual(report['putts']['miss_directions']['short'], 1)
        self.assertEqual(report['execution_by_action']['execute_shot']['average_seconds'], 12.5)

    def test_recorder_delegates_to_the_injected_repository(self):
        repository = create_autospec(TelemetryRepository, instance=True)
        recorder = SQLiteTelemetryRecorder(repository=repository)
        for name, event in (
            ('shot', ShotTelemetry(shot_id='s1', round_id='r1', hole_number=1)),
            ('putt', PuttTelemetry(putt_id='p1', round_id='r1', hole_number=1)),
            ('decision', DecisionTelemetry(decision_id='d1', recommendation_type='shot_plan')),
            ('execution', ExecutionTelemetry(execution_id='e1', action_name='confirm_result')),
        ):
            insert = getattr(repository, f'insert_{name}')
            insert.return_value = False
            self.assertIs(getattr(recorder, f'record_{name}')(event), False)
            insert.assert_called_once_with(event)
        self.assertEqual(SQLiteTelemetryRecorder(database=self.database).repository.database, self.database)
        with self.assertRaises(TypeError):
            SQLiteTelemetryRecorder(repository, database=self.database)

    def test_repository_queries_filter_and_order_typed_observations(self):
        repository = TelemetryRepository(self.database)
        self.assertEqual(repository.get_round_shots('r1'), [])
        self.assertEqual(repository.get_round_putts('r1'), [])
        self.assertEqual(repository.get_recent_failures(), [])
        self.assertFalse(self.database.exists())
        timestamp = datetime.fromisoformat(STAMP)
        first = ShotTelemetry(event_id='a', shot_id='s1', round_id='r1', hole_number=1,
                              success=False, timestamp=timestamp)
        second = replace(first, event_id='b', shot_id='s2')
        other = replace(first, event_id='c', round_id='r2', timestamp=timestamp + timedelta(seconds=1))
        for shot in (other, second, first):
            self.assertTrue(repository.insert_shot(shot))
        self.assertFalse(repository.insert_shot(first))
        putt = PuttTelemetry(putt_id='p1', round_id='r1', hole_number=1, made=False, timestamp=timestamp)
        self.assertTrue(repository.insert_putt(putt))
        self.assertTrue(repository.insert_putt(replace(putt, event_id='p2', round_id='r2')))
        self.assertEqual(repository.get_round_shots('r1'), [first, second])
        self.assertEqual(repository.get_round_putts('r1'), [putt])
        self.assertEqual(repository.get_recent_shots(limit=2), [other, second])
        self.assertEqual(repository.get_recent_shots(limit=0), [])
        with self.assertRaises(ValueError):
            repository.get_recent_shots(-1)
        with self.assertRaises(ValueError):
            repository.get_round_shots(None)
        repository.append_many(replace(other, event_id=f'batch-{i}', timestamp=timestamp + timedelta(seconds=i))
                               for i in range(2, 102))
        self.assertEqual(len(repository.get_recent_shots()), 100)

        failure = ExecutionTelemetry(event_id='failure-1', execution_id='e1', action_name='confirm_result',
                                     completed=False, timestamp=timestamp)
        later = replace(failure, event_id='failure-2', execution_id='e2', timestamp=other.timestamp)
        self.assertTrue(repository.insert_execution(later))
        self.assertTrue(repository.insert_execution(failure))
        self.assertTrue(repository.insert_execution(replace(failure, event_id='complete', completed=True)))
        self.assertTrue(repository.insert_execution(replace(failure, event_id='unknown', completed=None,
                                                             error_message='Interrupted')))
        self.assertEqual(repository.get_recent_failures(), [later, failure])

    def test_invalid_event_inputs_and_atomic_batch_rollback(self):
        with self.assertRaises(ValueError):
            TelemetryEvent(event_type='custom', timestamp=datetime(2026, 11, 28))
        with self.assertRaises(ValueError):
            PuttTelemetry(putt_id='p1', round_id='round-001', hole_number=2, made=None, miss_direction='left')
        with self.assertRaises(ValueError):
            ShotTelemetry(shot_id='s1', round_id='round-001', hole_number=2, power_pct=101)

        recorder = SQLiteTelemetryRecorder(self.database)
        generic = TelemetryEvent.create('custom')
        with self.assertRaises(TypeError):
            recorder.record_shot(generic)
        invalid = DecisionTelemetry(decision_id='d1', recommendation_type='shot_plan',
                                    recommendation={'non_finite': float('nan')})
        with self.assertRaises(ValueError):
            recorder.repository.append_many([generic, invalid])
        self.assertEqual(recorder.repository.list_events(), [])
        self.assertTrue(recorder.repository.append(generic))
        self.assertEqual(recorder.repository.list_events(), [generic])

    def test_later_putt_evidence_updates_summary_without_dropping_the_early_observation(self):
        fixture = FIXTURES / 'demo-round'
        source = (fixture / 'events.jsonl').read_text(encoding='utf-8').splitlines()
        runs = self.root / 'runs'
        run = runs / fixture.name
        run.mkdir(parents=True)
        log = run / 'events.jsonl'
        log.write_text('\n'.join(source[:3]) + '\n', encoding='utf-8')
        replay(self.database, runs)
        repository = TelemetryRepository(self.database)
        provisional, = repository.list_events(event_type='putt')
        self.assertIsNone(provisional.made)

        with log.open('a', encoding='utf-8') as stream:
            stream.write('\n'.join(source[3:6]) + '\n')
        artifact = 'hole_07_shot_01_capture.json'
        copyfile(fixture / artifact, run / artifact)
        replay(self.database, runs)
        events = repository.list_events(event_type='putt')
        self.assertEqual([event.made for event in events], [None, True])
        self.assertEqual(summarize(events)['putts']['attempts'], 1)
        self.assertEqual(summarize(events)['putts']['distance_bands'][0]['make_rate'], 1)

    def test_typed_exports_and_summary_from_replayed_events(self):
        replay(self.database, FIXTURES)
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(['--database', str(self.database), 'events', '--run-id', 'demo-blocked',
                                   '--event-type', 'decision', '--format', 'csv']), 0)
        row, = list(csv.DictReader(io.StringIO(output.getvalue())))
        self.assertEqual(row['event_type'], 'decision')
        self.assertIn('requires calibration', json.loads(row['payload'])['recommendation']['reason'])
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(['--database', str(self.database), 'events', '--event-type', 'putt']), 0)
        self.assertEqual([row['made'] for row in json.loads(output.getvalue())], [True, False, None])
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(['--database', str(self.database), 'summary']), 0)
        report = json.loads(output.getvalue())
        self.assertEqual(report['decision_counts'], {'blocked': 1, 'shot_plan': 2})
        self.assertEqual(report['execution_by_action']['confirm_result']['failures'], 1)
        self.assertEqual(report['execution_by_action']['execute_shot']['average_seconds'], 2.1)
        self.assertEqual(report['shots_by_club']['Putter']['average_execution_seconds'], 2.1)

    def test_tuning_metrics_use_attributed_evidence_and_one_timing_per_shot(self):
        repository = TelemetryRepository(self.database)
        analytics = TelemetryAnalytics(repository)
        self.assertIsNone(analytics.average_shot_execution_time())
        self.assertIsNone(analytics.performance_metrics().average_score)
        self.assertFalse(self.database.exists())
        start = datetime.fromisoformat(STAMP)
        shot_time = start + timedelta(seconds=1)
        planned = DecisionTelemetry(recommendation_type='approach', round_id='r1',
                                    shot_id='approach', timestamp=start)
        approach = ShotTelemetry(
            shot_id='approach', round_id='r1', hole_number=1, timestamp=shot_time,
            lie='FAIRWAY', club='7I', wind_adjusted=True, result_distance_remaining=9,
            execution_time_seconds=10, recommendation_followed=True, success=True,
        )
        sand = ShotTelemetry(
            shot_id='recovery', round_id='r1', hole_number=1, timestamp=shot_time,
            lie='BUNKER', club='SW', wind_speed=12, result_distance_remaining=12,
            recommendation_followed=True, success=False,
        )
        tee = ShotTelemetry(shot_id='tee', round_id='r1', hole_number=1, timestamp=shot_time,
                            shot_type='TEE', fairway_hit=True, hole_putts=2, round_score=70)
        other = replace(tee, event_id='other-tee', round_id='r2', fairway_hit=False,
                        hole_putts=3, round_score=74)
        timed = ExecutionTelemetry(
            action_name='execute_shot', execution_id='timed', duration_seconds=14,
            completed=True, round_id='r1', shot_id='recovery', timestamp=shot_time,
        )
        mirrored = replace(timed, event_id='mirrored', shot_id='approach', duration_seconds=30)
        putt = PuttTelemetry(putt_id='p1', round_id='r1', hole_number=1, timestamp=start)
        repository.append_many([
            planned, approach, sand, tee, other, timed, mirrored, putt,
            replace(putt, event_id='made', timestamp=shot_time, made=True),
            replace(putt, event_id='miss', putt_id='p2', made=False),
            replace(putt, event_id='unknown', putt_id='p3'),
        ])
        self.assertEqual(analytics.average_approach_accuracy(), 3)
        self.assertEqual(analytics.average_putting_accuracy(), 50)
        self.assertEqual(analytics.average_execution_time(), 12)
        self.assertEqual(analytics.sand_shot_accuracy(), 4)
        self.assertEqual(analytics.wind_adjustment_accuracy(), 3)
        self.assertEqual(analytics.club_performance()['7I']['average_remaining_ft'], 9)
        metrics = analytics.performance_metrics()
        self.assertEqual((metrics.rounds_played, metrics.average_score, metrics.average_putts_per_hole),
                         (2, 72, 2.5))
        self.assertEqual((metrics.fairway_accuracy_pct, metrics.successful_recommendations_pct),
                         (50, 50))

    def test_file_exports_respect_round_and_protect_the_database(self):
        replay(self.database, FIXTURES)
        repository = TelemetryRepository(self.database)
        exporter = TelemetryExporter(repository)
        before = self.database.read_bytes()
        csv_path = self.root / 'exports' / 'events.csv'
        self.assertEqual(exporter.export_csv(csv_path), csv_path)
        with csv_path.open(encoding='utf-8', newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), len(repository.list_events()))
        all_json = exporter.export_json(self.root / 'all.json')
        self.assertEqual(len(json.loads(all_json.read_text(encoding='utf-8'))), len(rows))
        round_json = exporter.export_round('demo-blocked', self.root / 'one.json')
        round_events = json.loads(round_json.read_text(encoding='utf-8'))
        self.assertTrue(round_events)
        self.assertEqual({event['round_id'] for event in round_events}, {'demo-blocked'})
        round_csv = exporter.export_round('demo-blocked', self.root / 'one.csv')
        with round_csv.open(encoding='utf-8', newline='') as stream:
            self.assertEqual({event['round_id'] for event in csv.DictReader(stream)}, {'demo-blocked'})
        with self.assertRaises(ValueError):
            exporter.export_json(self.database)
        with self.assertRaises(ValueError):
            exporter.export_round('demo-blocked', self.root / 'round.txt')
        self.assertEqual(self.database.read_bytes(), before)


if __name__ == '__main__':
    unittest.main()
