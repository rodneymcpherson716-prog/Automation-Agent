"""Own one transaction and translate database errors at its outer boundary."""

from contextlib import contextmanager

from exceptions.database_exceptions import RepositoryError


@contextmanager
def session_scope(session_factory):
    from sqlalchemy.exc import SQLAlchemyError

    with session_factory() as session:
        try:
            with session.begin():
                yield session
        except SQLAlchemyError as exc:
            raise RepositoryError('Database transaction failed') from exc
