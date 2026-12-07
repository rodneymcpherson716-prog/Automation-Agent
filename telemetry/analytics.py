"""Aggregate telemetry for shot, putting and execution tuning."""

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from statistics import mean

from telemetry.events import TelemetryEvent
from telemetry.models import DecisionTelemetry, ExecutionTelemetry, PuttTelemetry, ShotTelemetry


DISTANCE_BANDS = ((5, 4, 6), (10, 8, 12), (20, 16, 24))
MISS_DIRECTIONS = ('left', 'right', 'short', 'long', 'unknown')


def putt_statistics(observations):
    """Summarize triples of distance in feet, outcome and verified miss direction."""
    rows = list(observations)
    bands = []
    for center, minimum, maximum in DISTANCE_BANDS:
        counts = Counter(outcome for distance, outcome, _ in rows
                         if distance is not None and minimum <= distance <= maximum)
        verified = counts['holed'] + counts['missed']
        bands.append(dict(center_ft=center, min_ft=minimum, max_ft=maximum,
                          holed=counts['holed'], missed=counts['missed'], unknown=counts['unknown'],
                          verified_samples=verified, make_rate=counts['holed'] / verified if verified else None))
    directions = Counter(direction or 'unknown' for _, outcome, direction in rows if outcome == 'missed')
    return dict(attempts=len(rows), distance_bands=bands,
                miss_directions={key: directions[key] for key in MISS_DIRECTIONS})


def _average(values):
    known = [value for value in values if value is not None]
    return mean(known) if known else None


def _latest_attempts(events, attempt_id, result):
    latest = {}
    for event in events:
        key = (event.round_id, getattr(event, attempt_id))
        candidate = (getattr(event, result) is not None, event.timestamp, event.event_id)
        prior = latest.get(key)
        if prior is None or candidate > prior[0]:
            latest[key] = (candidate, event)
    return [event for _, event in latest.values()]


def _club_performance(shots):
    shots_by_club = defaultdict(list)
    for shot in shots:
        shots_by_club[shot.club or 'unknown'].append(shot)

    shot_summary = {}
    for club, group in sorted(shots_by_club.items()):
        successful = sum(shot.success is True for shot in group)
        failed = sum(shot.success is False for shot in group)
        known = successful + failed
        shot_summary[club] = dict(
            attempts=len(group), verified_outcomes=known, unknown=len(group) - known,
            success_rate=successful / known if known else None,
            average_remaining_ft=_average(shot.result_distance_remaining for shot in group),
            average_execution_seconds=_average(shot.execution_time_seconds for shot in group),
        )
    return shot_summary


def _latest_shots(events):
    return _latest_attempts((event for event in events if isinstance(event, ShotTelemetry)),
                            'shot_id', 'success')


def _latest_putts(events):
    return _latest_attempts((event for event in events if isinstance(event, PuttTelemetry)),
                            'putt_id', 'made')


def _percentage(flags):
    known = [flag for flag in flags if flag is not None]
    return 100 * sum(known) / len(known) if known else None


def _remaining_yards(shots):
    average = _average(shot.result_distance_remaining for shot in shots)
    return average / 3 if average is not None else None


def _approach_accuracy(shots, events):
    plans = defaultdict(list)
    for event in events:
        if (isinstance(event, DecisionTelemetry) and event.round_id and event.shot_id
                and event.recommendation_type in ('shot_plan', 'approach')):
            plans[(event.round_id, event.shot_id)].append(event)
    approaches = []
    for shot in shots:
        shot_type = shot.shot_type
        if shot_type is None:
            plan = max((event for event in plans[(shot.round_id, shot.shot_id)]
                        if event.timestamp <= shot.timestamp),
                       key=lambda event: (event.timestamp, event.event_id), default=None)
            if plan is not None:
                shot_type = plan.recommendation.get('objective') or plan.recommendation_type
        if isinstance(shot_type, str) and shot_type.casefold() == 'approach':
            approaches.append(shot)
    return _remaining_yards(approaches)


def _shot_execution_time(shots, events):
    durations = {(shot.round_id, shot.shot_id): shot.execution_time_seconds for shot in shots
                 if shot.execution_time_seconds is not None}
    executions = {}
    for event in events:
        if (isinstance(event, ExecutionTelemetry) and event.action_name == 'execute_shot'
                and event.completed is True and event.duration_seconds is not None):
            key = ((event.round_id, event.shot_id) if event.shot_id is not None
                   else (event.round_id, None, event.execution_id))
            previous = executions.get(key)
            if previous is None or (event.timestamp, event.event_id) > (previous.timestamp, previous.event_id):
                executions[key] = event
    for key, event in executions.items():
        durations.setdefault(key, event.duration_seconds)
    return _average(durations.values())


@dataclass(frozen=True)
class PerformanceMetrics:
    rounds_played: int
    average_score: float | None
    average_putts_per_hole: float | None
    fairway_accuracy_pct: float | None
    approach_accuracy_yards: float | None
    average_execution_time: float | None
    successful_recommendations_pct: float | None


class TelemetryAnalytics:
    """Calculate tuning metrics from the latest stored evidence."""

    def __init__(self, repository):
        self.repository = repository

    def _events(self):
        return self.repository.list_events(missing_ok=True)

    def average_approach_accuracy(self) -> float | None:
        """Average remaining yards for explicitly identified approach shots."""
        events = self._events()
        return _approach_accuracy(_latest_shots(events), events)

    def average_putting_accuracy(self) -> float | None:
        """Percentage of putts made among the putts with verified results."""
        return _percentage(putt.made for putt in _latest_putts(self._events()))

    def average_shot_execution_time(self) -> float | None:
        events = self._events()
        return _shot_execution_time(_latest_shots(events), events)

    average_execution_time = average_shot_execution_time

    def club_performance(self) -> dict:
        return _club_performance(_latest_shots(self._events()))

    def sand_shot_accuracy(self) -> float | None:
        """Average remaining yards for shots played from a bunker."""
        return _remaining_yards(shot for shot in _latest_shots(self._events())
                                if shot.lie and shot.lie.casefold() in ('bunker', 'sand'))

    def wind_adjustment_accuracy(self) -> float | None:
        """Average remaining yards for shots explicitly marked wind-adjusted."""
        return _remaining_yards(shot for shot in _latest_shots(self._events()) if shot.wind_adjusted is True)

    def performance_metrics(self) -> PerformanceMetrics:
        events = self._events()
        shots, putts = _latest_shots(events), _latest_putts(events)
        rounds = {event.round_id for event in (*shots, *putts)}
        scores, hole_putts = {}, {}
        for shot in sorted(shots, key=lambda item: (item.timestamp, item.event_id)):
            if shot.round_score is not None:
                scores[shot.round_id] = shot.round_score
            if shot.hole_putts is not None:
                hole_putts[shot.round_id, shot.hole_number] = shot.hole_putts
        return PerformanceMetrics(
            rounds_played=len(rounds),
            average_score=_average(scores.values()),
            average_putts_per_hole=_average(hole_putts.values()),
            fairway_accuracy_pct=_percentage(shot.fairway_hit for shot in shots),
            approach_accuracy_yards=_approach_accuracy(shots, events),
            average_execution_time=_shot_execution_time(shots, events),
            successful_recommendations_pct=_percentage(
                shot.success for shot in shots if shot.recommendation_followed is True
            ),
        )


def summarize(events: Iterable[TelemetryEvent]) -> dict:
    """Use the latest shot and putt observation per attempt and count all decision events."""
    events = list(events)
    executions_by_action = defaultdict(list)
    decisions = Counter()
    for event in events:
        if isinstance(event, DecisionTelemetry):
            decisions[event.recommendation_type] += 1
        elif isinstance(event, ExecutionTelemetry):
            executions_by_action[event.action_name].append(event)

    execution_summary = {}
    for action, group in sorted(executions_by_action.items()):
        retries = [event.retry_count for event in group if event.retry_count is not None]
        execution_summary[action] = dict(
            observations=len(group), completed=sum(event.completed is True for event in group),
            failures=sum(event.completed is False for event in group),
            unknown=sum(event.completed is None for event in group),
            average_seconds=_average(event.duration_seconds for event in group),
            reported_retries=sum(retries) if retries else None,
        )

    outcomes = {True: 'holed', False: 'missed', None: 'unknown'}
    return dict(shots_by_club=_club_performance(_latest_shots(events)), decision_counts=dict(sorted(decisions.items())),
                execution_by_action=execution_summary, putts=putt_statistics(
                    (putt.putt_length_ft, outcomes[putt.made], putt.miss_direction)
                    for putt in _latest_putts(events)
                ))
