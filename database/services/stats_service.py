"""Summarize recorded carry and proximity using consistent units."""

from database.session_scope import session_scope


class StatsService:
    def __init__(self, session_factory):
        self._session_factory = session_factory

    def average_distance_by_club(self):
        return self._by_club()

    def clubs_by_proximity(self, minimum_yards, maximum_yards):
        return self._by_club((minimum_yards, maximum_yards))

    def _by_club(self, bounds=None):
        from sqlalchemy import func, select

        with session_scope(self._session_factory) as session:
            tables = session.info['tables']
            club, shot, result = (tables[name] for name in ('clubs', 'shots', 'shot_results'))
            joined = club.join(shot, shot.c.club_id == club.c.id).join(result, result.c.shot_id == shot.c.id)
            measurement, label = result.c.carry_distance, 'average_carry_yards'
            if bounds is not None:
                measurement, label = self._distance_feet(result), 'average_pin_feet'
            statement = (select(club.c.name.label('club'), func.avg(measurement).label(label),
                                func.count(measurement).label('samples'))
                         .select_from(joined).where(measurement.is_not(None)).group_by(club.c.id))
            if bounds is not None:
                statement = statement.where(shot.c.target_unit == 'yd',
                                            shot.c.target_distance.between(*bounds)).order_by(label, club.c.name)
            else:
                statement = statement.order_by(club.c.name)
            return [dict(row) for row in session.execute(statement).mappings()]

    @staticmethod
    def _distance_feet(result):
        from sqlalchemy import case

        return case(
            (result.c.final_distance_unit == 'yd', result.c.final_distance_to_pin * 3),
            (result.c.final_distance_unit == 'ft', result.c.final_distance_to_pin),
        )

    def average_distance_to_pin(self):
        from sqlalchemy import func, select

        with session_scope(self._session_factory) as session:
            result = session.info['tables']['shot_results']
            feet = self._distance_feet(result)
            statement = select(func.avg(feet).label('average_pin_feet'), func.count(feet).label('samples'))
            return dict(session.execute(statement).mappings().one())
