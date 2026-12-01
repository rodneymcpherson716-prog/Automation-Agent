"""Errors exposed by the database service boundary."""


class RepositoryError(RuntimeError):
    """A database operation failed."""


class CreateError(RepositoryError):
    """Could not create a row."""


class UpdateError(RepositoryError):
    """Could not update a row."""


class DeleteError(RepositoryError):
    """Could not delete a row."""
