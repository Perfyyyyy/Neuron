import numpy as np
from ..module import Module
from ...core.tensor import Tensor

class Flatten(Module):
    def __init__(self, start_dim = 1, end_dim = -1):
        super().__init__()

        self.start_dim = start_dim
        self.end_dim = end_dim

    def forward(self, x):
        if not isinstance(x, Tensor):
            x = Tensor(x)

        ndim = x.ndim

        if ndim == 0:
            raise ValueError('Scalar tensor not accepted')

        start = (self.start_dim + ndim if self.start_dim < 0 else self.start_dim)
        end = (self.end_dim + ndim if self.end_dim < 0 else self.end_dim)

        if start < 0 or start >= ndim or end < 0 or end >= ndim:
            raise IndexError('Dimensions out of range')

        if start > end:
            raise ValueError('start_dim must be less than or equal to end_dim')

        new_shape = (x.shape[:start] + (int(np.prod(x.shape[start:end + 1])),) + x.shape[end + 1:])
        return x.reshape(new_shape)

    def extraRepresentation(self):
        return(f'start_dim = {self.start_dim}, end_dim = {self.end_dim}')