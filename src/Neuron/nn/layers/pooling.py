from ...core.convolution import maxPool2d, avgPool2d
from ..module import Module

class _Pool2d(Module):
    def __init__(self, kernel_size, stride = None, padding = 0):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = kernel_size if stride is None else stride
        self.padding = padding

    def extraRepresentation(self):
        return f'kernel_size = {self.kernel_size}, stride = {self.stride}, padding = {self.padding}'

class MaxPool2d(_Pool2d):
    def forward(self, x):
        return maxPool2d(x, self.kernel_size, self.stride, self.padding)

class AvgPool2d(_Pool2d):
    def forward(self, x):
        return avgPool2d(x, self.kernel_size, self.stride, self.padding)