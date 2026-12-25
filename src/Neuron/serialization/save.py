import json
import os
import tempfile
from collections.abc import Mapping
import numpy as np
from ..core.tensor import Tensor

FORMAT_VERSION = 1

def _encode(value, arrays):
    if isinstance(value, Tensor):
        value = value.numpy()

    if isinstance(value, np.ndarray):
        if value.dtype == object:
            raise TypeError('Object arrays can\'t be saved')
        name = f'array_{len(arrays)}'
        arrays[name] = value
        return {'type': 'array', 'name': name}

    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (bool, int, float, str)):
        return value

    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise TypeError('Dictionary keys must be strings')
        return {'type': 'dict', 'items': {k: _encode(v, arrays) for k, v in value.items()}}

    if isinstance(value, (list, tuple)):
        kind = 'tuple' if isinstance(value, tuple) else 'list'
        return {'type': kind, 'items': [_encode(v, arrays) for v in value]}

    raise TypeError(f'Can\'t save a value of type {type(value).__name__}')

def save(obj, path):
    arrays = {}
    header = json.dumps({'version': FORMAT_VERSION, 'data': _encode(obj, arrays)})
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok = True)
    handle, temporary = tempfile.mkstemp(dir = folder, suffix = '.tmp')
    try:
        with os.fdopen(handle, 'wb') as file:
            np.savez(file, header = np.array(header), **arrays)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)

def saveModel(model, path):
    save(model.stateDict(), path)

def saveCheckpoint(path, model, optimizer = None, **extra):
    checkpoint = {'model': model.stateDict(), 'extra': extra}
    if optimizer is not None:
        checkpoint['optimizer'] = optimizer.stateDict()
    save(checkpoint, path)