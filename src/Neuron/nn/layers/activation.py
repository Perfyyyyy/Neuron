import numpy as np
from ..module import Module
from ...core import operations as ops
from ...core.tensor import Tensor

class ReLU(Module):
    def forward(self, x):
        if not isinstance(x, Tensor):
            x = Tensor(x)
        return x * (x.data > 0).astype(x.dtype)

class Sigmoid(Module):
    def forward(self,x):
        if not isinstance(x, Tensor):
            x = Tensor(x)
        return ops.sigmoid(x)

class Tanh(Module):
    def forward(self, x):
        if not isinstance(x, Tensor):
            x = Tensor(x)
        return ops.tanh(x)

class Softmax(Module):
    def __init__(self, dim = -1):
        super().__init__()
        if isinstance(dim, bool) or not isinstance(dim, (int, np.integer)):
            raise TypeError('dim must be an integer')
        self.dim = int(dim)

    def forward(self, x):
        if not isinstance(x, Tensor):
            x = Tensor(x)
        if x.ndim == 0:
            raise ValueError('Softmax requires atleast a 1D tensor')

        dim = self.dim % x.ndim
        shifted = (x - ops.tensorMax(x, axis = dim, keepdims = True))
        exponentials = ops.exp(shifted)
        denominator = ops.tensorSum(exponentials, axis = dim, keepdims = True)
        return exponentials / denominator

    def extraRepresentation(self):
        return f'dim = {self.dim}'

class Identity(Module):
    def forward(self, x):
        return x