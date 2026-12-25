import json
import numpy as np
from .save import FORMAT_VERSION

def _decode(value, arrays):
    if not isinstance(value, dict):
        return value

    kind = value['type']
    if kind == 'array':
        return arrays[value['name']]
    if kind == 'dict':
        return {k: _decode(v, arrays) for k, v in value['items'].items()}

    items = [_decode(v, arrays) for v in value['items']]
    return tuple(items) if kind == 'tuple' else items

def load(path):
    with np.load(path, allow_pickle = False) as arrays:
        if 'header' not in arrays:
            raise ValueError(f'{path} is not a Neuron save file')

        header = json.loads(arrays['header'].item())
        if header.get('version') != FORMAT_VERSION:
            raise ValueError(f'Unsupported save format version: {header.get("version")}')

        return _decode(header['data'], arrays)

def loadModel(model, path, strict = True):
    return model.loadStateDict(load(path), strict = strict)

def loadCheckpoint(path, model, optimizer = None):
    checkpoint = load(path)

    if 'model' not in checkpoint:
        raise ValueError('Not a checkpoint. Use loadModel for a saved model')
    if optimizer is not None and 'optimizer' not in checkpoint:
        raise ValueError('This checkpoint has no optimizer state')

    model.loadStateDict(checkpoint['model'])
    if optimizer is not None:
        optimizer.loadStateDict(checkpoint['optimizer'])
    return checkpoint['extra']