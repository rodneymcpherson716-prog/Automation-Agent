"""Repository operations over the bundled SQLite schema."""

from sqlalchemy import select
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.exc import SQLAlchemyError

from exceptions.database_exceptions import CreateError, DeleteError, UpdateError


class Repository:
    def __init__(self, session, name):
        self.session = session
        self.table = session.info['tables'][name]

    @staticmethod
    def as_dict(row):
        return dict(row)

    def get_all(self):
        return self.session.execute(select(self.table).order_by(self.table.c.id)).mappings().all()

    def get_by_id(self, identity):
        statement = select(self.table).where(self.table.c.id == identity)
        return self.session.execute(statement).mappings().one_or_none()

    def create(self, **values):
        try:
            statement = self.table.insert().values(**values).returning(self.table)
            return self.session.execute(statement).mappings().one()
        except SQLAlchemyError as exc:
            raise CreateError(f'Could not create row in {self.table.name}') from exc

    def update(self, identity, **values):
        if not values:
            raise ValueError(f'No values provided to update {self.table.name}')
        try:
            statement = self.table.update().where(self.table.c.id == identity).values(**values)
            return self.session.execute(statement.returning(self.table)).mappings().one_or_none()
        except SQLAlchemyError as exc:
            raise UpdateError(f'Could not update row in {self.table.name}') from exc

    def delete(self, identity):
        try:
            statement = self.table.delete().where(self.table.c.id == identity)
            return bool(self.session.execute(statement).rowcount)
        except SQLAlchemyError as exc:
            raise DeleteError(f'Could not delete row in {self.table.name}') from exc


class NamedRepository(Repository):
    def create_if_missing(self, name, **fields):
        table = self.table
        try:
            statement = sqlite_insert(table).values(name=name, **fields)
            self.session.execute(statement.on_conflict_do_nothing(index_elements=[table.c.name]))
            return self.session.execute(select(table).where(table.c.name == name)).mappings().one()
        except SQLAlchemyError as exc:
            raise CreateError(f'Could not ensure name in {table.name}') from exc


class ShotRepository(Repository):
    def log_shot(self, *, distance=None, distance_unit=None, **values):
        if distance is not None:
            values['target_distance'] = distance
            is_putt = str(values.get('mode') or '').upper() == 'PUTT'
            values['target_unit'] = distance_unit or ('ft' if is_putt else 'yd')
        return self.create(**values)


class ResultRepository(Repository):
    def record_result(self, *, distance_to_pin=None, distance_unit=None, surface=None,
                      carry=None, rollout=None, **values):
        if distance_to_pin is not None:
            values.update(final_distance_to_pin=distance_to_pin,
                          final_distance_unit=distance_unit or 'ft')
        for field, value in [('landing_surface', surface), ('carry_distance', carry),
                             ('rollout_distance', rollout)]:
            if value is not None:
                values[field] = value
        return self.create(**values)
