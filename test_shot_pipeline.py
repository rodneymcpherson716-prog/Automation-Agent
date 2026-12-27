"""Verify the decision cutoff and the power-to-accuracy handoff offline."""

from dataclasses import dataclass
import unittest
from unittest.mock import Mock

from agent.decision_engine import DecisionEngine, ShotOption
from agent.shot_pipeline import ShotTiming, build_plan, completion_plan, execute_stroke, ranked_completion_plan
from vision_engine import PowerCalibration


@dataclass
class Meter:
    origin: int = 20
    zero: int = 100
    return_origin: int = 20


class ShotPipelineTests(unittest.TestCase):
    def test_decision_score_uses_all_four_surface_weights(self):
        self.assertEqual(DecisionEngine.evaluate_shot(ShotOption({}, 100, 85, 15)), -15)
        for surface, expected in (('in_fairway', 35), ('on_green', 85), ('in_bunker', -40), ('in_water', -90)):
            with self.subTest(surface=surface):
                shot = ShotOption({}, 100, 85, 15, **{surface: True})
                self.assertEqual(DecisionEngine.evaluate_shot(shot), expected)

    def test_decision_prioritizes_staying_in_play_before_distance_or_score(self):
        water = ShotOption({}, 120, 120, 0, in_water=True)
        bunker = ShotOption({}, 120, 120, 0, in_bunker=True)
        safe = ShotOption({}, 100, 20, 80, in_fairway=True)
        engine = DecisionEngine(lambda *_: {}, lambda: False)
        engine.generate_shots = lambda _: iter((water, bunker, safe))
        self.assertIs(engine.decide({}), safe)

    def test_round_selects_layup_over_a_verified_water_landing(self):
        state = dict(mode='FULL', shot=2, lie='FAIRWAY', distance=180, club_range=220,
                     unit='yd', club_unit='yd', putt=False, distance_source='verified_hole_hud',
                     elevation_ft=0., wind=dict(mean_mph=0., screen_dx=0., screen_dy=0.),
                     verified_hazards=[dict(kind='WATER', start=165, end=200, unit='yd', current_aim=True)])
        for model in (None, PowerCalibration()):
            with self.subTest(model=type(model).__name__):
                target = ranked_completion_plan(state, model, ShotTiming(lambda: 0, best_effort=True))
                self.assertEqual(target['strategy_target'], 155)
                self.assertAlmostEqual(target['power'], 155 / 220)
                self.assertEqual(target['objective'], 'LAYUP')
                self.assertAlmostEqual(target['decision']['score'], -25)
                self.assertFalse(target['decision']['estimated_water'])
                self.assertEqual(state['distance'], 180)

    def test_round_without_verified_pin_aim_uses_existing_plan(self):
        state = dict(mode='FULL', shot=2, lie='FAIRWAY', distance=180, club_range=220,
                     unit='yd', club_unit='yd', putt=False, distance_source='floating_target',
                     verified_hazards=[dict(kind='WATER', start=165, end=200, unit='yd', current_aim=True)])
        plan = ranked_completion_plan(state, None, ShotTiming(lambda: 0, best_effort=True))
        self.assertEqual(plan, build_plan(state, None))

    def test_ranking_does_not_plan_another_candidate_after_cutoff(self):
        state = dict(mode='FULL', shot=2, lie='FAIRWAY', distance=180, club_range=220,
                     unit='yd', club_unit='yd', putt=False, distance_source='verified_hole_hud',
                     verified_hazards=[dict(kind='WATER', start=165, end=200, unit='yd', current_aim=True)])
        model = Mock()
        model.plan.return_value = dict(power=180 / 220, unclipped_power=180 / 220)
        timing = ShotTiming(Mock(side_effect=[0, 9, 10, 10]), best_effort=True)
        plan = ranked_completion_plan(state, model, timing)
        model.plan.assert_called_once()
        self.assertEqual(plan['power'], 180 / 220)
        self.assertIn('while ranking shots', plan['fallback_reason'])

    def test_decision_deadline_blocks_before_swing(self):
        clock = Mock(side_effect=[0, 10])
        timing = ShotTiming(clock)
        with self.assertRaisesRegex(RuntimeError, 'stopped before swing'):
            timing.before_swing()

    def test_completion_deadline_uses_verified_selected_range(self):
        timing = ShotTiming(Mock(side_effect=[0, 10, 11]), best_effort=True)
        self.assertTrue(timing.out_of_analysis_time())
        state = dict(mode='FULL', lie='FAIRWAY', distance=60, club_range=100,
                     unit='yd', club_unit='yd', putt=False)
        self.assertEqual(completion_plan(state, 'deadline')['power'], .60)
        headwind_uphill = dict(state, elevation_ft=9.0, wind=dict(mean_mph=10.0, screen_dx=0.0, screen_dy=1.0))
        self.assertGreater(completion_plan(headwind_uphill, 'deadline')['power'], .60)
        short_putt = dict(mode='PUTT', lie='GREEN', distance=1.0, club_range=30,
                          unit='ft', club_unit='ft', putt=True, elevation_ft=0.0, green_speed=10.0)
        self.assertAlmostEqual(completion_plan(short_putt, 'deadline')['power'], 1.5 / 30)
        timing.before_swing()
        self.assertEqual(timing.summary()['decision_seconds'], 11)

    def test_completion_uses_bounded_bunker_wedge_and_requires_verified_lie(self):
        state = dict(lie='BUNKER', mode='FULL', club_name='SW', distance=10, club_range=70,
                     unit='yd', club_unit='yd', putt=False)
        plan = completion_plan(state, 'bunker')
        self.assertEqual((plan['objective'], plan['power']), ('RECOVERY', .55))
        self.assertTrue(plan['automatic_swing_allowed'])
        with self.assertRaisesRegex(ValueError, 'verified bunker lie and airborne wedge'):
            completion_plan(dict(state, club_name='DR'), 'bunker')

    def test_observed_power_sets_the_accuracy_origin_once(self):
        clock = Mock(side_effect=range(7))
        timing = ShotTiming(clock)
        timing.before_swing()
        drag, click = Mock(return_value=.5), Mock()
        actual = execute_stroke(None, None, {}, None, Meter(), .6, drag, click, timing)
        self.assertEqual(actual, .5)
        click.assert_called_once_with(None, None, {}, Meter(return_origin=60), None)
        self.assertEqual(timing.summary()['stage_seconds'], {'set_power': 1, 'accuracy': 1, 'execution': 4})

    def test_rough_policy_keeps_the_calibrated_power(self):
        state = dict(lie='ROUGH', par=5, club_name='7I')
        model = Mock()
        model.plan.return_value = {'power': .87}
        plan = build_plan(state, model)
        self.assertEqual((plan['risk_level'], plan['objective'], plan['power']), ('LOW', 'RECOVERY', .87))
        self.assertIsNone(plan['expected_score'])

    def test_spin_advice_uses_the_approach_conditions(self):
        model = Mock()
        model.plan.return_value = {'power': .45}
        state = dict(lie='FAIRWAY',mode='PITCH',wind={'mean_mph': 10},target_hole_link=True)
        downhill = build_plan(dict(state,green_speed=10,elevation_ft=-2),model)
        uphill = build_plan(dict(state,green_speed=7,elevation_ft=2),model)
        unknown = build_plan(dict(state,green_speed=10),model)
        self.assertEqual(downhill['spin_advice']['direction'], 'BACKSPIN')
        self.assertEqual(uphill['spin_advice']['direction'], 'TOPSPIN')
        self.assertIsNone(downhill['spin'])
        self.assertIsNone(unknown['spin_advice'])
