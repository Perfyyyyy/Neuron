from contextlib import contextmanager
from contextvars import ContextVar

_enabled = ContextVar('gradEnabled', default = True)

def isGradEnabled():
    return _enabled.get()

@contextmanager
def noGrad():
    token = _enabled.set(False)
    try:
        yield
    finally:
        _enabled.reset(token)