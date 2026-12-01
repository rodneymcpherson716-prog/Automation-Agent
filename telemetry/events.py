"""Common event identity and timestamp."""

from dataclasses import dataclass, field
from datetime import UTC, datetime
from uuid import uuid4


@dataclass(frozen=True, kw_only=True)
class TelemetryEvent:
    event_type: str
    event_id: str = field(default_factory=lambda: str(uuid4()))
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))
    round_id: str | None = None
    shot_id: str | None = None

    def __post_init__(self):
        for name in ('event_id', 'event_type', 'round_id', 'shot_id'):
            value = getattr(self, name)
            if value is None and name in ('round_id', 'shot_id'):
                continue
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f'{name} must be a nonempty string')
        if not isinstance(self.timestamp, datetime) or self.timestamp.utcoffset() is None:
            raise ValueError('timestamp must include a UTC offset')
        object.__setattr__(self, 'timestamp', self.timestamp.astimezone(UTC))

    @staticmethod
    def create(event_type: str) -> 'TelemetryEvent':
        return TelemetryEvent(event_type=event_type)
