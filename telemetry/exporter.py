"""Write telemetry reports to JSON or CSV streams."""

import csv
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from telemetry.models import event_document


EVENT_COLUMNS = ('event_id', 'event_type', 'timestamp', 'round_id', 'shot_id', 'payload')


def write_json(document, stream):
    json.dump(document, stream, indent=2, allow_nan=False)
    stream.write('\n')


def _csv_cell(value):
    if isinstance(value, (dict, list)):
        value = json.dumps(value, sort_keys=True, allow_nan=False)
    if isinstance(value, str) and value[:1] in ('=', '+', '-', '@', '\t', '\r'):
        return "'" + value
    return value


def write_csv(rows, columns, stream):
    writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore', lineterminator='\n')
    writer.writeheader()
    for row in rows:
        writer.writerow({key: _csv_cell(value) for key, value in row.items()})


def export_events(events, stream, *, output_format='json'):
    documents = (event_document(event) for event in events)
    if output_format == 'json':
        write_json(list(documents), stream)
    elif output_format == 'csv':
        def csv_rows():
            for document in documents:
                row = {key: document.pop(key) for key in EVENT_COLUMNS if key != 'payload'}
                yield dict(row, payload=document)

        write_csv(csv_rows(), EVENT_COLUMNS, stream)
    else:
        raise ValueError('output_format must be json or csv')


class TelemetryExporter:
    """Export a database snapshot or a single round to a local file."""

    def __init__(self, repository):
        self.repository = repository

    def export_csv(self, path) -> Path:
        return self._export(path, 'csv')

    def export_json(self, path) -> Path:
        return self._export(path, 'json')

    def export_round(self, round_id: str, path) -> Path:
        if not isinstance(round_id, str) or not round_id.strip():
            raise ValueError('round_id must be a nonempty string')
        output_format = Path(path).suffix.lower().removeprefix('.')
        if output_format not in ('csv', 'json'):
            raise ValueError('Round export path must end in .csv or .json')
        return self._export(path, output_format, round_id=round_id)

    def _export(self, path, output_format, *, round_id=None) -> Path:
        target = Path(path)
        database = self.repository.database
        if target.resolve() == database.resolve() or (
                target.exists() and database.exists() and target.samefile(database)):
            raise ValueError('Export destination must differ from the telemetry database')
        events = self.repository.list_events(round_id=round_id, missing_ok=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with NamedTemporaryFile(mode='w', encoding='utf-8', newline='', dir=target.parent,
                                    delete=False) as stream:
                temporary = Path(stream.name)
                export_events(events, stream, output_format=output_format)
            temporary.replace(target)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return target
