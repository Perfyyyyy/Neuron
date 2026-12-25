import numpy as np
from ..module import Module
from Neuron.core.tensor import Tensor

class Dropout(Module):
    def __init__(self, p = 0.5, seed = None):
        super().__init__()
        if not isinstance(p, (int, float, np.integer, np.floating)):
            raise TypeError('p must be a number')

        if not 0.0 <= float(p) < 1.0:
            raise ValueError('p must be 0 <= p < 1')

        self.p = float(p)
        self._rng = np.random.default_rng(seed)

    def forward(self, x):
        if not isinstance(x, Tensor):
            x = Tensor(x)

        if not self.training or self.p == 0.0:
            return x

        keep_probability = 1.0 - self.p
        mask = (np.asarray(self._rng.random(x.shape)) < keep_probability)
        scaled_mask = (mask.astype(x.dtype) / keep_probability)

        return x * Tensor(scaled_mask)

    def extraRepresentation(self):
        return f'p = {self.p}'