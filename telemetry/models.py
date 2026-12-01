"""Typed events with explicit units and nullable observations."""

from dataclasses import asdict, dataclass, field
from datetime import datetime
import math
from uuid import uuid4

from telemetry.events import TelemetryEvent


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{name} must be a nonempty string')


def _number(value, name, low=0, high=math.inf):
    if value is None:
        return
    if (type(value) not in (int, float) or not low <= value <= high
            or not -math.inf < value < math.inf):
        raise ValueError(f'{name} must be a finite number in [{low}, {high}]')


def _hole(value):
    if value is not None and (type(value) is not int or not 1 <= value <= 18):
        raise ValueError('hole_number must be between 1 and 18')


def _flag(value, name):
    if value is not None and type(value) is not bool:
        raise ValueError(f'{name} must be a boolean or None')


@dataclass(frozen=True, kw_only=True)
class ShotTelemetry(TelemetryEvent):
    """Shot measurements. Wind uses mph and degrees, remaining distance uses feet."""

    event_type: str = field(default='shot', init=False)
    shot_id: str = field()
    round_id: str = field()
    hole_number: int
    distance_yards: float | None = None
    lie: str | None = None
    wind_speed: float | None = None
    wind_direction: float | None = None
    club: str | None = None
    power_pct: float | None = None
    spin_type: str | None = None
    execution_time_seconds: float | None = None
    result_distance_remaining: float | None = None
    success: bool | None = None
    shot_type: str | None = None
    fairway_hit: bool | None = None
    wind_adjusted: bool | None = None
    recommendation_followed: bool | None = None
    hole_putts: int | None = None
    round_score: int | None = None

    def __post_init__(self):
        super().__post_init__()
        _text(self.shot_id, 'shot_id')
        _text(self.round_id, 'round_id')
        _hole(self.hole_number)
        if self.hole_number is None:
            raise ValueError('hole_number is required for a shot')
        _number(self.distance_yards, 'distance_yards')
        _number(self.wind_speed, 'wind_speed')
        _number(self.wind_direction, 'wind_direction', high=360)
        _number(self.power_pct, 'power_pct', high=100)
        _number(self.execution_time_seconds, 'execution_time_seconds')
        _number(self.result_distance_remaining, 'result_distance_remaining')
        for name in ('success', 'fairway_hit', 'wind_adjusted', 'recommendation_followed'):
            _flag(getattr(self, name), name)
        for name in ('lie', 'club', 'spin_type', 'shot_type'):
            value = getattr(self, name)
            if value is not None:
                _text(value, name)
        for name, minimum in (('hole_putts', 0), ('round_score', 1)):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < minimum):
                raise ValueError(f'{name} must be an integer of at least {minimum}')


@dataclass(frozen=True, kw_only=True)
class PuttTelemetry(TelemetryEvent):
    """Putting measurements. Planned and observed power use percent."""

    event_type: str = field(default='putt', init=False)
    putt_id: str
    round_id: str = field()
    hole_number: int | None
    putt_length_ft: float | None = None
    break_degrees: float | None = None
    planned_power_pct: float | None = None
    observed_power_pct: float | None = None
    result_ft_remaining: float | None = None
    made: bool | None = None
    miss_direction: str | None = None
    break_direction: str | None = None
    result_source: str | None = None

    def __post_init__(self):
        super().__post_init__()
        _text(self.putt_id, 'putt_id')
        _text(self.round_id, 'round_id')
        _hole(self.hole_number)
        _number(self.putt_length_ft, 'putt_length_ft')
        _number(self.break_degrees, 'break_degrees', -360, 360)
        _number(self.planned_power_pct, 'planned_power_pct', high=100)
        _number(self.observed_power_pct, 'observed_power_pct', high=100)
        _number(self.result_ft_remaining, 'result_ft_remaining')
        _flag(self.made, 'made')
        if self.result_source is not None:
            _text(self.result_source, 'result_source')
        if self.break_direction not in (None, 'left', 'right', 'straight'):
            raise ValueError('break_direction must be left, right, straight or None')
        if self.miss_direction == 'made' and self.made is True:
            object.__setattr__(self, 'miss_direction', None)
        if (self.miss_direction is not None and
                (self.made is not False or self.miss_direction not in ('left', 'right', 'short', 'long'))):
            raise ValueError('miss_direction requires a verified miss and a supported direction')


@dataclass(frozen=True, kw_only=True)
class DecisionTelemetry(TelemetryEvent):
    event_type: str = field(default='decision', init=False)
    decision_id: str = field(default_factory=lambda: str(uuid4()))
    recommendation_type: str
    inputs: dict = field(default_factory=dict)
    recommendation: dict = field(default_factory=dict)
    confidence: float | None = None

    def __post_init__(self):
        super().__post_init__()
        _text(self.decision_id, 'decision_id')
        _text(self.recommendation_type, 'recommendation_type')
        if not isinstance(self.inputs, dict) or not isinstance(self.recommendation, dict):
            raise ValueError('inputs and recommendation must be dictionaries')
        _number(self.confidence, 'confidence', high=1)


@dataclass(frozen=True, kw_only=True)
class ExecutionTelemetry(TelemetryEvent):
    event_type: str = field(default='execution', init=False)
    execution_id: str
    action_name: str
    duration_seconds: float | None = None
    completed: bool | None = None
    retry_count: int | None = None
    error_message: str | None = None

    def __post_init__(self):
        super().__post_init__()
        _text(self.execution_id, 'execution_id')
        _text(self.action_name, 'action_name')
        _number(self.duration_seconds, 'duration_seconds')
        _flag(self.completed, 'completed')
        if self.retry_count is not None and (type(self.retry_count) is not int or self.retry_count < 0):
            raise ValueError('retry_count must be a nonnegative integer')
        if self.error_message is not None and not isinstance(self.error_message, str):
            raise ValueError('error_message must be a string or None')


EVENT_MODELS = dict(shot=ShotTelemetry, putt=PuttTelemetry, decision=DecisionTelemetry,
                    execution=ExecutionTelemetry)


def event_document(event: TelemetryEvent) -> dict:
    expected = EVENT_MODELS.get(event.event_type, TelemetryEvent)
    if type(event) is not expected:
        raise TypeError(f'{event.event_type} requires {expected.__name__}')
    document = asdict(event)
    document['timestamp'] = event.timestamp.isoformat(timespec='microseconds')
    return document


def event_from_document(document: dict) -> TelemetryEvent:
    fields = dict(document)
    model = EVENT_MODELS.get(fields['event_type'])
    if model is not None:
        del fields['event_type']
    fields['timestamp'] = datetime.fromisoformat(fields['timestamp'])
    return (model or TelemetryEvent)(**fields)
