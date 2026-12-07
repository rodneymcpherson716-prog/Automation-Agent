"""Keep the original failure authoritative while releasing resources."""

from contextlib import contextmanager


def cleanup_error(stage, error):
    return f'{stage}: {type(error).__name__}: {error}'


@contextmanager
def preserve_failure(stage, cleanup, *args, **kwargs):
    try:
        yield
    except BaseException as primary:
        try:
            cleanup(*args, **kwargs)
        except Exception as error:
            primary.add_note(cleanup_error(stage, error))
            for note in getattr(error, '__notes__', ()):
                primary.add_note(note)
        raise
    else:
        cleanup(*args, **kwargs)
