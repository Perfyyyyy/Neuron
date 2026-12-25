import math
import numpy as np

from ..initialization import kaimingUniform
from ..module import Module
from ..parameter import Parameter
from ...core.tensor import Tensor

class Linear(Module):
    def __init__(self, in_features, out_features, bias = True, dtype = np.float32, rng = None):
        super().__init__()
        for name, value in (('in_features', in_features), ('out_features', out_features)):
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise TypeError(f'{name} must be an integer')

            if value <= 0:
                raise ValueError(f'{name} must be positive')

        if not isinstance(bias, (bool, np.bool_)):
            raise TypeError('Bias must be a boolean')

        dtype = np.dtype(dtype)

        if not np.issubdtype(dtype, np.floating):
            raise TypeError('Linear dtype must be floating point')

        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.use_bias = bool(bias)

        weight = kaimingUniform((self.out_features, self.in_features), a = math.sqrt(5), dtype = dtype, rng = rng)
        self.weight = Parameter(weight)
        self.bias = (Parameter(np.zeros(self.out_features, dtype = dtype)) if self.use_bias else None)

    def forward(self, x):
        if not isinstance(x, Tensor):
            x = Tensor(x)

        if x.ndim == 0:
            raise ValueError('Linear needs atleast 1 dimensional input')

        if x.shape[-1] != self.in_features:
            raise ValueError(f'Expected the last dimension to be {self.in_features} but got {x.shape[-1]}')
        output = x @ self.weight.T

        if self.bias is not None:
            output = output + self.bias

        return output

    def extraRepresentation(self):
        return (f'in_features = {self.in_features}, out_features = {self.out_features}, bias = {self.use_bias}')