"""Share one SQLite transaction across all repositories."""

import sys

from database.session_scope import session_scope


class UnitOfWork:
    def __init__(self, session_factory):
        self._factory = session_factory
        self._scope = None
        self.session = None

    def __enter__(self):
        from database.repositories import NamedRepository, Repository, ResultRepository, ShotRepository

        if self._scope is not None:
            raise RuntimeError('Unit of work is already active')
        scope = session_scope(self._factory)
        self.session = scope.__enter__()
        self._scope = scope
        try:
            self.courses = NamedRepository(self.session, 'courses')
            self.holes = Repository(self.session, 'holes')
            self.clubs = NamedRepository(self.session, 'clubs')
            self.shots = ShotRepository(self.session, 'shots')
            self.results = ResultRepository(self.session, 'shot_results')
            self.recommendations = Repository(self.session, 'recommendations')
            self.wind = Repository(self.session, 'wind_conditions')
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise
        return self

    def __exit__(self, *failure):
        if self._scope is None:
            return False
        try:
            return self._scope.__exit__(*failure)
        finally:
            self.session = None
            self._scope = None
            for attr in ('courses', 'holes', 'clubs', 'shots', 'results', 'recommendations', 'wind'):
                if hasattr(self, attr):
                    delattr(self, attr)
