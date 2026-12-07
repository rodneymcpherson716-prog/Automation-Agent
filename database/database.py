"""Open the bundled relational schema or initialize a new SQLite database."""

from functools import lru_cache
from pathlib import Path


DEFAULT_DATABASE = Path(__file__).resolve().parents[1] / 'runtime_data' / 'caddie.sqlite3'
SCHEMA = Path(__file__).with_name('schema.sql')


@lru_cache(maxsize=1)
def _schema():
    return SCHEMA.read_text(encoding='utf-8')


def make_session_factory(database=DEFAULT_DATABASE):
    from sqlalchemy import MetaData, URL, create_engine, event
    from sqlalchemy.orm import sessionmaker

    if str(database) != ':memory:':
        database = Path(database).resolve()
        database.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(URL.create('sqlite', database=str(database)))

    @event.listens_for(engine, 'connect')
    def enable_foreign_keys(connection, _):
        connection.execute('PRAGMA foreign_keys = ON')
        connection.execute('PRAGMA busy_timeout = 5000')
        if str(database) != ':memory:':
            connection.execute('PRAGMA journal_mode = WAL')

    try:
        raw = engine.raw_connection()
        try:
            raw.driver_connection.executescript(_schema())
        finally:
            raw.close()
        with engine.connect() as connection:
            metadata = MetaData()
            metadata.reflect(bind=connection)
    except BaseException:
        engine.dispose()
        raise
    return sessionmaker(bind=engine, info={'tables': metadata.tables})
