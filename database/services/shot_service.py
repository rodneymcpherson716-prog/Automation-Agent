"""Persist an observed shot and its result as one transaction."""

import logging
from uuid import uuid4

from database.unit_of_work import UnitOfWork
from exceptions.database_exceptions import RepositoryError


LOGGER = logging.getLogger(__name__)


class ShotService:
    def __init__(self, session_factory=None, *, uow_factory=None):
        if session_factory is None and uow_factory is None:
            raise ValueError('A session or unit-of-work factory is required')
        self._uow_factory = uow_factory or (lambda: UnitOfWork(session_factory))

    @staticmethod
    def _save(uow, shot_data, result_data, *, skip_empty_result=False):
        shot = uow.shots.log_shot(**shot_data)
        if skip_empty_result and not result_data:
            return uow.shots.as_dict(shot), None
        result = uow.results.record_result(shot_id=shot.id, **result_data)
        return uow.shots.as_dict(shot), uow.results.as_dict(result)

    def save_shot_result(self, shot_data, result_data):
        try:
            with self._uow_factory() as uow:
                return self._save(uow, shot_data, result_data)
        except RepositoryError:
            LOGGER.exception('Shot recording failed', extra={
                'hole': shot_data.get('hole_id', shot_data.get('hole_number')),
                'club': shot_data.get('club_id'),
                'distance': shot_data.get('distance', shot_data.get('target_distance')),
            })
            raise

    def recent_shots(self, limit=50):
        from sqlalchemy import select

        with self._uow_factory() as uow:
            table = uow.shots.table
            statement = select(table).order_by(table.c.id.desc()).limit(limit)
            return [dict(row) for row in uow.session.execute(statement).mappings()]

    def save_manual_shot(self, state, recommendation, result_data, *, club_name, power=None,
                         artifact=None):
        from database.models import PlaySession

        with self._uow_factory() as uow:
            session_id = state.get('session_id')
            if session_id is None:
                play = PlaySession(session_uuid=str(uuid4()))
                uow.session.add(play)
                uow.session.flush()
                session_id = play.id
            club = uow.clubs.create_if_missing(club_name)
            wind = state.get('wind')
            wind_id = None
            if wind:
                heading = wind.get('heading_degrees')
                wind_id = uow.wind.create(
                    speed=wind.get('mean_mph'), low_mph=wind.get('low_mph'),
                    high_mph=wind.get('high_mph'), screen_dx=wind.get('screen_dx'),
                    screen_dy=wind.get('screen_dy'),
                    direction=str(heading) if heading is not None else None,
                    direction_reference='screen' if heading is not None else None,
                ).id
            suggested = recommendation['club']
            shot, result = self._save(uow, dict(
                session_id=session_id, hole_id=state.get('hole_id'), hole_number=state.get('hole'),
                par=state.get('par'), stroke=state.get('shot'), club_id=club.id, wind_id=wind_id,
                distance=state.get('distance'), distance_unit=state.get('unit'), mode=state.get('mode'),
                elevation_change=state.get('elevation_ft'), lie=state.get('lie'), power_percent=power,
                recommended=club_name.casefold() == suggested.casefold(),
                artifact=str(artifact) if artifact else None,
            ), result_data, skip_empty_result=True)
            uow.recommendations.create(
                shot_id=shot['id'], recommended_club=suggested,
                recommended_power=recommendation.get('power'), recommended_spin=recommendation.get('spin'),
                confidence=recommendation.get('confidence'),
            )
            return shot, result
