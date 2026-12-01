"""The application's write interface for observed telemetry."""

from abc import ABC, abstractmethod
from os import PathLike

from telemetry.models import DecisionTelemetry, ExecutionTelemetry, PuttTelemetry, ShotTelemetry
from telemetry.repository import TelemetryRepository


class TelemetryRecorder(ABC):
    @abstractmethod
    def record_shot(self, shot: ShotTelemetry) -> bool:
        """Record a shot. Return whether a new event was stored."""

    @abstractmethod
    def record_putt(self, putt: PuttTelemetry) -> bool:
        """Record a putt. Return whether a new event was stored."""

    @abstractmethod
    def record_decision(self, decision: DecisionTelemetry) -> bool:
        """Record a decision. Return whether a new event was stored."""

    @abstractmethod
    def record_execution(self, execution: ExecutionTelemetry) -> bool:
        """Record an execution observation. Return whether a new event was stored."""


class SQLiteTelemetryRecorder(TelemetryRecorder):
    def __init__(self, repository: TelemetryRepository | str | PathLike[str] | None = None,
                 *, database: str | PathLike[str] | None = None):
        if repository is None:
            if database is None:
                raise TypeError('A telemetry repository or database path is required')
            repository = database
        elif database is not None:
            raise TypeError('Pass either a telemetry repository or a database path')
        self.repository = (TelemetryRepository(repository)
                           if isinstance(repository, (str, PathLike)) else repository)

    def record_shot(self, shot: ShotTelemetry) -> bool:
        return self.repository.insert_shot(shot)

    def record_putt(self, putt: PuttTelemetry) -> bool:
        return self.repository.insert_putt(putt)

    def record_decision(self, decision: DecisionTelemetry) -> bool:
        return self.repository.insert_decision(decision)

    def record_execution(self, execution: ExecutionTelemetry) -> bool:
        return self.repository.insert_execution(execution)
