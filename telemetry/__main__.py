"""Replay shot decisions and report putting performance."""

import argparse
from contextlib import closing
from pathlib import Path
import sqlite3
import sys

from telemetry.analytics import summarize
from telemetry.audit import default_database, replay
from telemetry.exporter import export_events, write_csv, write_json
from telemetry.putts import putt_report
from telemetry.repository import decision_events, open_readonly, read_events


EVENT_COLUMNS = ('run_id', 'event_line', 'shot_id', 'occurred_at', 'stage', 'details')
PUTT_COLUMNS = ('shot_id', 'run_id', 'hole', 'stroke', 'distance_ft', 'break_direction', 'break_degrees',
                'requested_power_fraction', 'observed_power_fraction', 'result',
                'result_source', 'miss_direction', 'remaining_distance')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=default_database())
    commands = parser.add_subparsers(dest='command', required=True)
    replay_parser = commands.add_parser('replay', help='index event logs and completed captures')
    replay_parser.add_argument('--runs', type=Path, default=Path('automation_debug/runs'))
    for command in ('audit', 'putts', 'events', 'summary'):
        report_parser = commands.add_parser(command, help=f'export {command} from SQLite')
        report_parser.add_argument('--run-id', help='only include this run directory name')
        if command != 'summary':
            report_parser.add_argument('--format', choices=('json', 'csv'), default='json')
        if command == 'events':
            report_parser.add_argument('--event-type', help='only include this event type')
    args = parser.parse_args(argv)

    try:
        if args.command == 'replay':
            write_json(replay(args.database, args.runs), sys.stdout)
            return 0
        with closing(open_readonly(args.database)) as connection, connection:
            if args.command in ('events', 'summary'):
                events = read_events(connection, round_id=args.run_id, event_type=getattr(args, 'event_type', None))
                if args.command == 'events':
                    export_events(events, sys.stdout, output_format=args.format)
                else:
                    write_json(summarize(events), sys.stdout)
                return 0
            if args.command == 'audit':
                result = decision_events(connection, args.run_id)
                csv_rows, columns = result, EVENT_COLUMNS
            else:
                result = putt_report(connection, args.run_id)
                csv_rows, columns = result['putts'], PUTT_COLUMNS
        if args.format == 'csv':
            write_csv(csv_rows, columns, sys.stdout)
        else:
            write_json(result, sys.stdout)
    except (OSError, sqlite3.Error, ValueError) as exc:
        parser.exit(1, f'{exc}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
