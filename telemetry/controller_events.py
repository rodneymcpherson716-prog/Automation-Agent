"""Translate persisted controller evidence into the public event models."""

from datetime import datetime
from uuid import NAMESPACE_URL, uuid5
import json
import math

from telemetry.models import DecisionTelemetry, ExecutionTelemetry, PuttTelemetry, ShotTelemetry
from telemetry.putts import putt_attempts
from telemetry.repository import decision_events, has_table


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _measurement(value, low=0, high=math.inf):
    return value if type(value) in (int, float) and low <= value <= high and value < math.inf else None


def _label(value):
    return value if isinstance(value, str) and value.strip() else None


def _percent(value):
    fraction = _measurement(value, high=1)
    return None if fraction is None else fraction * 100


def _distance_feet(value):
    value = _mapping(value)
    distance = _measurement(value.get('value'))
    unit = value.get('unit')
    if distance is None or unit not in ('ft', 'yd'):
        return None
    return _measurement(distance * 3) if unit == 'yd' else distance


def _metadata(event, kind, identity):
    key = json.dumps(['automation-agent/telemetry/v1', event['run_id'], kind, identity])
    return dict(event_id=str(uuid5(NAMESPACE_URL, key)), round_id=event['run_id'],
                shot_id=event['shot_id'], timestamp=datetime.fromisoformat(event['occurred_at']))


def _decision(event):
    stage, details = event['stage'], event['details']
    inputs = ('hole', 'stroke', 'mode', 'distance', 'distance_unit', 'lie', 'wind')
    outputs = ('selected_club', 'recommended_club', 'requested_power_fraction', 'spin_advice',
               'objective', 'risk_level', 'expected_score', 'club', 'power', 'source',
               'abstentions', 'block_reason', 'reason')
    return DecisionTelemetry(
        **_metadata(event, 'decision', event['event_line']),
        decision_id=f"{event['run_id']}:{event['event_line']}",
        recommendation_type={'planned': 'shot_plan', 'shadow_recommendation': 'shadow',
                             'blocked': 'blocked'}[stage],
        inputs={key: details[key] for key in inputs if key in details},
        recommendation={key: details[key] for key in outputs if key in details},
        confidence=_measurement(details.get('confidence'), high=1),
    )


def _execution(event, action, completed):
    details = event['details']
    retries = details.get('retry_count')
    return ExecutionTelemetry(
        **_metadata(event, 'execution', event['event_line']),
        execution_id=f"{event['run_id']}:{event['event_line']}",
        action_name=action, completed=completed,
        duration_seconds=_measurement(details.get('duration_seconds')),
        retry_count=retries if type(retries) is int and retries >= 0 else None,
        error_message=details.get('reason') if isinstance(details.get('reason'), str) else None,
    )


def _spin_type(value):
    if isinstance(value, str):
        return _label(value)
    if isinstance(value, dict):
        for key in ('spin_type', 'recommended_spin', 'type', 'label'):
            label = _label(value.get(key))
            if label is not None:
                return label
    return None


def _verified_int(value, minimum=0):
    return value if type(value) is int and value >= minimum else None


def _shot(row, source, plan, shadow=None, verified_hole_putts=None):
    capture = json.loads(row['capture_json'])
    before, checks = capture['before'], capture['verification']
    after = _mapping(capture.get('after'))
    result = _mapping(capture.get('result'))
    shadow = _mapping(shadow)
    attributed = checks.get('result_belongs_to_tigerwould52') is True
    position = _mapping(result.get('final_position'))
    wind = _mapping(before.get('wind')) if checks.get('before_wind') is True else {}
    timing = _mapping(_mapping(capture.get('performance')).get('stage_seconds'))
    distance = _measurement(row['target_distance'])
    if row['target_unit'] == 'ft' and distance is not None:
        distance /= 3
    lie = _label(before.get('lie')) if checks.get('before_lie') is True else None
    final_lie = _label(position.get('lie')) if attributed else None
    shot_type = ('PUTT' if row['mode'] == 'PUTT' else
                 'TEE' if lie == 'TEE' and row['stroke'] == 1 and row['mode'] == 'FULL' else
                 _label(plan.get('objective')))
    par = before.get('par')
    eligible_tee = shot_type == 'TEE' and type(par) is int and par >= 4 and final_lie is not None
    wind_speed = _measurement(wind.get('mean_mph'))
    spin_type = _spin_type(capture.get('spin_advice')) or _spin_type(plan.get('spin_advice'))

    # Populate wind_adjusted only from explicit boolean evidence or verified non-putt wind planning.
    wind_adjusted = None
    for candidate in (plan.get('wind_adjusted'), capture.get('wind_adjusted')):
        if type(candidate) is bool:
            wind_adjusted = candidate
            break
    if wind_adjusted is None and checks.get('before_wind') is True and wind_speed is not None:
        if row['mode'] == 'PUTT' or wind_speed == 0:
            wind_adjusted = False
        elif plan.get('requested_power_fraction') is not None or plan.get('power') is not None:
            wind_adjusted = True

    # Populate recommendation_followed from explicit boolean or verified selected vs recommended club.
    recommendation_followed = None
    for candidate in (plan.get('recommendation_followed'), capture.get('recommendation_followed')):
        if type(candidate) is bool:
            recommendation_followed = candidate
            break
    if recommendation_followed is None:
        selected_club = _label(plan.get('selected_club')) or _label(row['club'])
        recommended_club = (_label(plan.get('recommended_club'))
                            or _label(shadow.get('recommended_club'))
                            or _label(shadow.get('club')))
        if selected_club is not None and recommended_club is not None:
            recommendation_followed = selected_club.casefold() == recommended_club.casefold()

    # Populate hole_putts from attributed evidence or verified holed-out putt count for the hole.
    hole_putts = None
    if attributed:
        hole_putts = (_verified_int(result.get('hole_putts'), 0)
                      if result.get('hole_putts') is not None
                      else _verified_int(after.get('hole_putts'), 0))
    if hole_putts is None and verified_hole_putts is not None:
        hole_putts = _verified_int(verified_hole_putts, 0)

    # Populate round_score only when explicitly recorded and attributed.
    round_score = None
    if attributed:
        scorecard = _mapping(after.get('scorecard'))
        for candidate in (result.get('round_score'), result.get('actual_score'),
                          after.get('round_score'), scorecard.get('total')):
            score = _verified_int(candidate, 1)
            if score is not None:
                round_score = score
                break

    return ShotTelemetry(
        **_metadata(source, 'shot', row['shot_id']),
        hole_number=row['hole'], distance_yards=distance, club=_label(row['club']),
        lie=lie, shot_type=shot_type,
        fairway_hit=final_lie == 'FAIRWAY' if eligible_tee else None,
        wind_speed=wind_speed,
        wind_direction=_measurement(wind.get('heading_degrees'), high=360),
        power_pct=_percent(row['observed_power_fraction']),
        spin_type=spin_type,
        execution_time_seconds=_measurement(timing.get('execution')),
        result_distance_remaining=_distance_feet(position.get('distance_to_hole')) if attributed else None,
        success=result['success'] if attributed and type(result.get('success')) is bool else None,
        wind_adjusted=wind_adjusted,
        recommendation_followed=recommendation_followed,
        hole_putts=hole_putts,
        round_score=round_score,
    )


def _latest(timeline, *stages):
    return next((timeline[stage] for stage in stages if stage in timeline), None)


def events_from_run(connection, run_id):
    """Project an indexed run without invoking the controller or using wall-clock guesses."""
    timelines = {}
    for source in decision_events(connection, run_id):
        stage, shot_id = source['stage'], source['shot_id']
        timeline = timelines.setdefault(shot_id, {})
        timeline[stage] = source
        if stage in ('planned', 'shadow_recommendation', 'blocked'):
            yield _decision(source)
        if stage == 'swing_initiated':
            yield _execution(source, 'execute_shot', None)
        elif stage == 'input_sent':
            yield _execution(source, 'execute_shot', True)
        elif stage == 'transition_verified':
            yield _execution(source, 'confirm_result', True)
        elif stage == 'unverified':
            if 'input_sent' in timeline:
                yield _execution(source, 'confirm_result', False)
            else:
                yield _execution(source, 'execute_shot', None)

    if not timelines:
        return
    putt_rows = putt_attempts(connection, run_id)
    # Count putts per hole only when every observed putt on that hole has a verified
    # outcome and the final putt was verified holed out (never guess incomplete holes).
    putts_by_hole = {}
    for putt_row in putt_rows:
        hole = putt_row['hole']
        if type(hole) is int and 1 <= hole <= 18:
            putts_by_hole.setdefault(hole, []).append(putt_row)
    verified_hole_putts = {}
    for hole, group in putts_by_hole.items():
        if group and all(item['result'] in ('holed', 'missed') for item in group) and group[-1]['result'] == 'holed':
            verified_hole_putts[hole] = len(group)

    captured = set()
    if has_table(connection, 'shots'):
        shot_rows = list(connection.execute('SELECT * FROM shots WHERE run_id = ?', (run_id,)))
        last_shot_for_hole = {}
        for row in shot_rows:
            last_shot_for_hole[row['hole']] = row['shot_id']
        for row in shot_rows:
            shot_id = row['shot_id']
            captured.add(shot_id)
            timeline = timelines.get(shot_id, {})
            source = _latest(timeline, 'capture_recorded', 'transition_verified')
            if source is not None:
                hole_putts = (verified_hole_putts.get(row['hole'])
                              if last_shot_for_hole.get(row['hole']) == shot_id else None)
                yield _shot(
                    row, source,
                    timeline.get('planned', {}).get('details', {}),
                    shadow=timeline.get('shadow_recommendation', {}).get('details', {}),
                    verified_hole_putts=hole_putts,
                )

    outcomes = {'holed': True, 'missed': False, 'unknown': None}
    for row in putt_rows:
        shot_id = row['shot_id']
        source = _latest(timelines.get(shot_id, {}), 'capture_recorded', 'transition_verified',
                         'unverified', 'input_sent', 'swing_initiated')
        if source is None:
            continue
        hole = row['hole']
        identity = [shot_id, source['event_line'], shot_id in captured]
        yield PuttTelemetry(
            **_metadata(source, 'putt', identity), putt_id=shot_id,
            hole_number=hole if type(hole) is int and 1 <= hole <= 18 else None,
            putt_length_ft=row['distance_ft'], break_direction=row['break_direction'],
            break_degrees=row['break_degrees'],
            planned_power_pct=_percent(row['requested_power_fraction']),
            observed_power_pct=_percent(row['observed_power_fraction']),
            result_ft_remaining=_distance_feet(row['remaining_distance']),
            made=outcomes[row['result']], miss_direction=row['miss_direction'],
            result_source=row['result_source'],
        )
