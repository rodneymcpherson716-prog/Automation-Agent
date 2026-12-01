"""Transactional manual-caddie services."""

from database.services.shot_service import ShotService
from database.services.stats_service import StatsService
from database.unit_of_work import UnitOfWork


class CaddieService:
    def __init__(self, session_factory):
        self._session_factory = session_factory

    def save_recommendation(self, shot_id, club, *, confidence=None, power=None, spin=None):
        with UnitOfWork(self._session_factory) as uow:
            row = uow.recommendations.create(
                shot_id=shot_id, recommended_club=club,
                recommended_power=power, recommended_spin=spin, confidence=confidence,
            )
            return uow.recommendations.as_dict(row)

    def recommendations_for_shot(self, shot_id):
        return self._recommendations('shot_id', lambda column: column == shot_id)

    def high_confidence_recommendations(self, minimum=.8):
        return self._recommendations('confidence', lambda column: column >= minimum)

    def _recommendations(self, field, condition):
        from sqlalchemy import select

        with UnitOfWork(self._session_factory) as uow:
            table = uow.recommendations.table
            statement = select(table).where(condition(table.c[field])).order_by(table.c.id)
            return [dict(row) for row in uow.session.execute(statement).mappings()]


__all__ = ['CaddieService', 'ShotService', 'StatsService']
