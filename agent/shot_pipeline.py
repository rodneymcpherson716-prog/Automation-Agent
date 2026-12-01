"""Bound the decision phase and preserve the verified stroke handoff."""

from dataclasses import replace
import math
from time import perf_counter

from automation_core import plan_power
from terrain_handler import bunker_power_estimate, is_bunker_state


class ShotTiming:
    def __init__(self, clock=perf_counter):
        self.clock = clock
        self.started = clock()
        self.swing_started = None
        self.stage_seconds = {}

    def require_decision_budget(self):
        now = self.clock()
        if now - self.started >= 60:
            raise RuntimeError('Decision exceeded its 60-second budget; stopped before swing')
        return now

    def before_swing(self):
        self.swing_started = self.require_decision_budget()

    def record(self, stage, started, *, ended=None):
        elapsed = (self.clock() if ended is None else ended) - started
        self.stage_seconds[stage] = self.stage_seconds.get(stage, 0) + elapsed

    def summary(self):
        return dict(stage_seconds=dict(self.stage_seconds),
                    decision_seconds=(self.swing_started - self.started
                                      if self.swing_started is not None else None))


def _spin_advice(state):
    elevation, speed = state.get('elevation_ft'), state.get('green_speed')
    if (state.get('mode') not in ('FULL', 'PITCH', 'CHIP') or not state.get('target_hole_link')
            or not all(type(value) in (int, float) and math.isfinite(value)
                       for value in (elevation, speed))):
        return None
    if elevation < 0 and speed >= 9:
        return dict(direction='BACKSPIN', reason='Downhill target on a fast green')
    if elevation > 0 and speed <= 8:
        return dict(direction='TOPSPIN', reason='Uphill target on a slow green')
    return None


def build_plan(state, model):
    if model is not None:
        plan = dict(model.plan(state))
    elif is_bunker_state(state):
        plan = bunker_power_estimate(state)
    else:
        plan = dict(power=plan_power(state), model='selected-range baseline')

    strategy = state.get('strategy') or {}
    if state.get('lie') in ('ROUGH', 'HEAVY ROUGH', 'BUNKER'):
        objective = 'RECOVERY'
    elif strategy.get('reasons') and strategy.get('hazards_verified') and (
            strategy.get('target') is not None and state.get('distance') is not None
            and strategy['target'] < state['distance']):
        objective = 'LAYUP'
    elif state.get('mode') == 'PUTT':
        objective = 'PUTT'
    elif state.get('lie') == 'TEE':
        objective = 'TEE'
    else:
        objective = 'APPROACH'
    plan.update(objective=objective, risk_level='LOW', expected_score=None,
                spin=None, spin_advice=_spin_advice(state))
    return plan


def execute_stroke(safety, sct, rect, reference, meter, power, drag, click, timing):
    if timing.swing_started is None:
        raise RuntimeError('Swing timing must be armed before execution')
    started = timing.clock()
    actual = drag(safety, sct, rect, reference, meter, power)
    timing.record('set_power', started)
    return_meter = replace(meter, return_origin=round(meter.zero - actual * (meter.zero - meter.origin)))
    started = timing.clock()
    click(safety, sct, rect, return_meter, reference)
    ended = timing.clock()
    timing.record('accuracy', started, ended=ended)
    timing.record('execution', timing.swing_started, ended=ended)
    return actual
