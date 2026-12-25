import numpy as np
from ..core.tensor import Tensor

def _array(x):
    return x.numpy() if isinstance(x, Tensor) else np.asarray(x)

def _pair(predictions, targets):
    predictions, targets = _array(predictions), _array(targets)
    if predictions.shape != targets.shape:
        raise ValueError(f'Prediction shape {predictions.shape} must match target shape {targets.shape}')
    if predictions.size == 0:
        raise ValueError('Metrics need at least one value')
    return predictions, targets

def accuracy(predictions, targets):
    predicted, targets = _pair(_array(predictions).argmax(axis = -1), targets)
    return float(np.mean(predicted == targets))

def binaryAccuracy(predictions, targets, threshold = 0.5):
    predictions, targets = _pair(predictions, targets)
    return float(np.mean((predictions > threshold) == (targets > 0.5)))

def meanSquaredError(predictions, targets):
    predictions, targets = _pair(predictions, targets)
    return float(np.mean((predictions - targets) ** 2))

def meanAbsoluteError(predictions, targets):
    predictions, targets = _pair(predictions, targets)
    return float(np.mean(np.abs(predictions - targets)))