import math
import numpy as np

def _rng(rng = None):
    return np.random.default_rng(rng)

def _floatingDType(dtype):
    dtype = np.dtype(dtype)

    if not np.issubdtype(dtype, np.floating):
        raise TypeError('Initialization dtype must be floating')
    return dtype

def calculateFanInOut(shape):
    shape = tuple(shape)
    if len(shape) < 2:
        raise ValueError('A weight shape must have at least two dimensions')

    receptive_field_size = (int(np.prod(shape[2:])) if len(shape) > 2 else 1)
    fan_in = int(shape[1]) * receptive_field_size
    fan_out = int(shape[0]) * receptive_field_size
    return fan_in, fan_out

def xavierUniform(shape, gain = 1.0, dtype = np.float32, rng = None):
    dtype = _floatingDType(dtype)
    fan_in, fan_out = calculateFanInOut(shape)

    if fan_in <= 0 or fan_out <= 0:
        raise ValueError('Weight dimensions must be positive')

    bound = float(gain) * math.sqrt(6.0 / (fan_in + fan_out))

    return _rng(rng).uniform(-bound, bound, size = shape).astype(dtype)

def xavierNormal(shape, gain = 1.0, dtype = np.float32, rng = None):
    dtype = _floatingDType(dtype)
    fan_in, fan_out = calculateFanInOut(shape)

    if fan_in <= 0 or fan_out <= 0:
        raise ValueError('Weight dimensions must be positive')

    std = float(gain) * math.sqrt(2.0 / (fan_in + fan_out))
    return _rng(rng).normal(0.0, std, size = shape).astype(dtype)

def kaimingUniform(shape, a = 0.0, mode = 'fan_in', dtype = np.float32, rng = None):
    dtype = _floatingDType(dtype)
    fan_in, fan_out = calculateFanInOut(shape)

    if mode not in ('fan_in', 'fan_out'):
        raise ValueError('mode must be \'fan_in\' or \'fan_out\'')

    fan = fan_in if mode == 'fan_in' else fan_out

    if fan <= 0:
        raise ValueError('Weight dimensions must be positive')

    gain = math.sqrt(2.0 / (1.0 + float(a) ** 2))
    bound = math.sqrt(3.0) * gain / math.sqrt(fan)

    return _rng(rng).uniform(-bound, bound, size = shape).astype(dtype)

def kaimingNormal(shape, a = 0.0, mode = 'fan_in', dtype = np.float32, rng = None):
    dtype = _floatingDType(dtype)
    fan_in, fan_out = calculateFanInOut(shape)

    if mode not in ('fan_in', 'fan_out'):
        raise ValueError('mode must be \'fan_in\' or \'fan_out\'')

    fan = fan_in if mode == 'fan_in' else fan_out

    if fan <= 0:
        raise ValueError('Weight dimensions must be positive')

    gain = math.sqrt(2.0 / (1.0 + float(a) ** 2))

    std = gain / math.sqrt(fan) 
    return _rng(rng).normal(0.0, std, size = shape).astype(dtype)
