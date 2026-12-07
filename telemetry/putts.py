"""Report putting outcomes and the evidence available for each attempt."""

import json

from learning_data import solo_owner
from telemetry.analytics import MISS_DIRECTIONS, putt_statistics
from telemetry.repository import decision_events, has_table


def _object(value):
    return value if isinstance(value, dict) else {}


def _bounded(value, low, high):
    return type(value) in (int, float) and low <= value <= high


def _solo_evidence(state):
    context = _object(state.get('game_context'))
    return isinstance(context.get('solo_evidence'), dict) and solo_owner(state)


def _verified_reading(reading, values):
    if (isinstance(reading, dict) and reading.get('verified') is True
            and isinstance(reading.get('source'), str) and reading['source'].strip()
            and reading.get('value') in values):
        return reading['value']
    return None


def _capture_result(capture):
    before, after = capture['before'], _object(capture.get('after'))
    checks = capture['verification']
    solo = _solo_evidence(before)
    motion = _object(after.get('motion'))
    shot_motion = (not motion.get('capture_error')
                   and (motion.get('scene_motion_observed') is True
                        or motion.get('moving_ball_candidate_tracked') is True))
    if (capture['outcome'] == 'complete' and after.get('complete') is True
            and before['hole'] == after.get('hole') and solo and shot_motion
            and after.get('putt_completion_evidence') == 'repeated_holed_out'):
        return 'holed', 'repeated_holed_out'
    if (capture['outcome'] == 'next' and shot_motion
            and after.get('movement_verification') == 'video motion plus stable stroke/HUD advance'
            and before['hole'] == after.get('hole') and after.get('shot') == before['shot'] + 1
            and (checks.get('result_belongs_to_tigerwould52') is True or (solo and _solo_evidence(after)))):
        return 'missed', 'attributed_stroke_advance'
    return 'unknown', None


def _capture_putts(connection, run_id):
    if not has_table(connection, 'shots'):
        return {}
    if run_id is not None:
        rows = connection.execute('SELECT * FROM shots WHERE mode = ? AND run_id = ?', ('PUTT', run_id))
    else:
        rows = connection.execute('SELECT * FROM shots WHERE mode = ?', ('PUTT',))
    putts = {}
    for row in rows:
        capture = json.loads(row['capture_json'])
        before, after = capture['before'], _object(capture.get('after'))
        result, result_source = _capture_result(capture)
        direction = (_verified_reading(after.get('putt_miss_direction'), MISS_DIRECTIONS[:-1])
                     if result == 'missed' else None)
        break_labels = ('left', 'right', 'straight')
        bend = after.get('putt_break')
        if _verified_reading(bend, break_labels) is None:
            bend = before.get('putt_break')
        break_direction = _verified_reading(bend, break_labels)
        degrees = bend.get('degrees') if break_direction is not None else None
        remaining = _object(_object(capture.get('result')).get('final_position')).get('distance_to_hole')
        if (capture['verification'].get('result_belongs_to_tigerwould52') is not True
                or not isinstance(remaining, dict) or remaining.get('unit') not in ('ft', 'yd')
                or not _bounded(remaining.get('value'), 0, 1000)):
            remaining = None
        target_distance = row['target_distance']
        target_unit = row['target_unit']
        if target_unit == 'ft' and _bounded(target_distance, .01, 1000):
            distance_ft = target_distance
        elif target_unit == 'yd' and _bounded(target_distance, .01, 1000):
            distance_ft = round(target_distance * 3.0, 2)
        else:
            distance_ft = None
        putts[row['shot_id']] = dict(
            shot_id=row['shot_id'], run_id=row['run_id'], hole=row['hole'], stroke=row['stroke'],
            distance_ft=distance_ft,
            break_direction=break_direction,
            break_degrees=degrees if _bounded(degrees, -360, 360) else None,
            requested_power_fraction=row['requested_power_fraction'],
            observed_power_fraction=row['observed_power_fraction'],
            result=result, result_source=result_source, miss_direction=direction,
            remaining_distance=remaining,
        )
    return putts


def putt_attempts(connection, run_id=None):
    putts = _capture_putts(connection, run_id)
    for event in decision_events(connection, run_id):
        details = event['details']
        if event['stage'] == 'input_sent' and event['shot_id'] in putts:
            row = putts[event['shot_id']]
            observed = details.get('observed_power_pct')
            if row['observed_power_fraction'] is None and _bounded(observed, 0, 100):
                row['observed_power_fraction'] = observed / 100
        if (event['stage'] != 'swing_initiated' or details.get('mode') != 'PUTT'
                or event['shot_id'] in putts):
            continue
        distance = details.get('distance') if details.get('distance_unit') == 'ft' else None
        power_pct = details.get('power_pct')
        hole, stroke = details.get('hole'), details.get('stroke')
        putts[event['shot_id']] = dict(
            shot_id=event['shot_id'], run_id=event['run_id'],
            hole=hole if type(hole) is int and 1 <= hole <= 18 else None,
            stroke=stroke if type(stroke) is int and stroke > 0 else None,
            distance_ft=distance if _bounded(distance, .01, 1000) else None,
            break_direction=None, break_degrees=None,
            requested_power_fraction=power_pct / 100 if _bounded(power_pct, 0, 100) else None,
            observed_power_fraction=None, result='unknown', result_source=None,
            miss_direction=None, remaining_distance=None,
        )

    return sorted(putts.values(), key=lambda row: (row['run_id'], row['hole'] or 0,
                                                   row['stroke'] or 0, row['shot_id']))


def putt_report(connection, run_id=None):
    rows = putt_attempts(connection, run_id)
    report = putt_statistics((row['distance_ft'], row['result'], row['miss_direction']) for row in rows)
    return dict(report, putts=rows)
