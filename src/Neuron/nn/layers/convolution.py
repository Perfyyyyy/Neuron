import math

import numpy as np

from ...core.convolution import conv2d, toPair
from ..initialization import kaimingUniform
from ..module import Module
from ..parameter import Parameter


class Conv2d(Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride = 1, padding = 0,
                 bias = True, dtype = np.float32, rng = None):
        super().__init__()
        for name, value in (('in_channels', in_channels), ('out_channels', out_channels)):
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
                raise ValueError(f'{name} must be a positive integer')
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = toPair(kernel_size, 'kernel_size', 1)
        self.stride = toPair(stride, 'stride', 1)
        self.padding = toPair(padding, 'padding', 0)
        shape = (self.out_channels, self.in_channels, *self.kernel_size)
        self.weight = Parameter(kaimingUniform(shape, a = math.sqrt(5), dtype = dtype, rng = rng))
        self.bias = Parameter(np.zeros(self.out_channels, dtype = dtype)) if bias else None

    def forward(self, x):
        return conv2d(x, self.weight, self.bias, self.stride, self.padding)

    def extraRepresentation(self):
        return (f'{self.in_channels}, {self.out_channels}, kernel_size = {self.kernel_size}, '
                f'stride = {self.stride}, padding = {self.padding}, bias = {self.bias is not None}')