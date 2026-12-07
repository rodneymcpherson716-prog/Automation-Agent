"""Rank executable power choices along the current verified line to the pin."""

from dataclasses import dataclass

from game_state import aim_linked_to_pin, current_aim_hazards
from learning_data import number


@dataclass(frozen=True)
class ShotOption:
    plan: dict
    target: float
    estimated_travel: float
    distance_to_pin: float  # yards, including when the live HUD reads in feet
    in_fairway: bool = False
    on_green: bool = False
    in_bunker: bool = False
    in_water: bool = False


class DecisionEngine:
    def __init__(self, plan_shot, out_of_time):
        self.plan_shot = plan_shot
        self.out_of_time = out_of_time

    def decide(self, state):
        return max(self.generate_shots(state), key=self.priority, default=None)

    @staticmethod
    def evaluate_shot(shot):
        score = -shot.distance_to_pin
        if shot.in_fairway:
            score += 50
        if shot.on_green:
            score += 100
        if shot.in_bunker:
            score -= 25
        if shot.in_water:
            score -= 75
        return score

    @classmethod
    def priority(cls, shot):
        return (
            not shot.in_water,
            not shot.in_bunker,
            -shot.distance_to_pin,
            cls.evaluate_shot(shot),
        )

    def generate_shots(self, state):
        pin, unit = state.get('distance'), state.get('unit')
        if not aim_linked_to_pin(state) or unit not in ('yd', 'ft') or not number(pin, .01, 1000):
            return

        hazards = current_aim_hazards(state) if unit == 'yd' else []
        strategy = state.get('strategy') or {}
        current_target = strategy.get('target')
        targets = [current_target if number(current_target, .01, 1000) else pin, pin]
        targets.extend(max(.5, hazard['start'] - 10.) for hazard in hazards if hazard['start'] <= pin)
        for target in dict.fromkeys(targets):
            if self.out_of_time():
                return
            try:
                plan = self.plan_shot(state, target)
            except ValueError:
                continue  # This range cannot execute that candidate.
            power, requested = plan.get('power'), plan.get('unclipped_power')
            if plan.get('automatic_swing_allowed') is False or not (
                    number(power, .025, 1) and number(requested, 1e-9)):
                continue
            # If the meter clips a requested stroke, scale its travel estimate.
            # This is an along-aim estimate, with no lateral or roll prediction.
            travel = target * power / requested
            zones = {hazard['kind'] for hazard in hazards if hazard['start'] <= travel <= hazard['end']}
            yield ShotOption(
                plan=plan, target=target, estimated_travel=travel,
                distance_to_pin=abs(pin - travel) / (3 if unit == 'ft' else 1),
                on_green=state.get('lie') == 'GREEN' and state.get('putt') is True and travel <= pin,
                in_bunker='BUNKER' in zones, in_water='WATER' in zones,
            )
