import numpy as np


class Compose:
    def __init__(self, transforms):
        self.transforms = list(transforms)

    def __call__(self, x):
        for transform in self.transforms:
            x = transform(x)
        return x


class ToFloat:
    def __init__(self, scale = 1.0, dtype = np.float32):
        if scale == 0:
            raise ValueError('scale must not be 0')
        if not np.issubdtype(dtype, np.floating):
            raise TypeError('dtype must be floating point')
        self.scale = scale
        self.dtype = dtype

    def __call__(self, x):
        return (np.asarray(x, dtype = self.dtype) / self.scale).astype(self.dtype)

class Normalize:
    def __init__(self, mean, std):
        self.mean = np.asarray(mean, dtype = np.float64)
        self.std = np.asarray(std, dtype = np.float64)
        if np.any(self.std <= 0):
            raise ValueError('std must be positive')

    def __call__(self, x):
        x = np.asarray(x)
        dtype = x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32
        return ((x - self.mean) / self.std).astype(dtype)

class Flatten:
    def __call__(self, x):
        return np.asarray(x).reshape(-1)

class RandomHorizontalFlip:
    def __init__(self, p = 0.5, seed = None):
        if not 0.0 <= p <= 1.0:
            raise ValueError('p must be 0 <= p <= 1')
        self.p = p
        self._rng = np.random.default_rng(seed)

    def __call__(self, x):
        if self._rng.random() < self.p:
            return np.flip(x, axis = -1).copy()
        return np.asarray(x)