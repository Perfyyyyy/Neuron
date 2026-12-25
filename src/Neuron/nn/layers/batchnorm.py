import numpy as np
from ...core.tensor import Tensor
from ...core import operations as ops
from ..module import Module
from ..parameter import Parameter

class _BatchNorm(Module):
    allowed_dimensions = ()
    def __init__(self, num_features, eps = 1e-5, momentum = 0.1, affine = True, track_running_stats = True, dtype = np.float32):
        super().__init__()

        if isinstance(num_features, bool) or not isinstance(num_features, (int, np.integer)):
            raise TypeError('num_features must be an integer')

        if num_features <= 0:
            raise ValueError('num_features must be positive')

        if isinstance(eps, (bool, np.bool_)) or not isinstance(eps, (int, float, np.integer, np.floating)):
            raise TypeError('eps must be a number')

        if not np.isfinite(eps) or eps <= 0:
            raise ValueError('eps must be positive and finite')

        if momentum is not None:
            if isinstance(momentum, (bool, np.bool_)) or not isinstance(momentum, (int, float, np.integer, np.floating)):
                raise TypeError('momentum must be a number or None')

            if not np.isfinite(momentum) or not 0 <= momentum <= 1:
                raise ValueError('momentum must be between 0 and 1')

        if not isinstance(affine, (bool, np.bool_)):
            raise TypeError('affine must be a boolean')

        if not isinstance(track_running_stats, (bool, np.bool_)):
            raise TypeError('track_running_stats must be a boolean')

        dtype = np.dtype(dtype)

        if not np.issubdtype(dtype, np.floating):
            raise TypeError('BatchNorm dtype must be floating point')

        self.num_features = int(num_features)
        self.eps = float(eps)
        self.momentum = (None if momentum is None else float(momentum))
        self.affine = bool(affine)
        self.track_running_stats = bool(track_running_stats)
        self.dtype = dtype
        self.weight = (Parameter(np.ones(self.num_features, dtype = dtype)) if self.affine else None)
        self.bias = (Parameter(np.zeros(self.num_features, dtype = dtype)) if self.affine else None)
        tracking = self.track_running_stats
        self.registerBuffer('running_mean', np.zeros(self.num_features, dtype = dtype) if tracking else None)
        self.registerBuffer('running_var', np.ones(self.num_features, dtype = dtype) if tracking else None)
        self.registerBuffer('num_batches_tracked', np.array(0, dtype = np.int64) if tracking else None)

    def resetRunningStats(self):
        if not self.track_running_stats:
            return self

        self.running_mean.data = np.zeros(self.num_features, dtype = self.dtype)
        self.running_var.data = np.ones(self.num_features, dtype = self.dtype)
        self.num_batches_tracked.data = np.array(0, dtype = np.int64)
        return self

    def resetParameters(self):
        if self.affine:
            self.weight.data = np.ones(self.num_features, dtype = self.dtype)
            self.bias.data = np.zeros(self.num_features, dtype = self.dtype)
            self.weight.zero_grad()
            self.bias.zero_grad()

        return self.resetRunningStats()

    def _updateRunningStats(self, batch_mean, batch_var, sample_count):
        batches = self.num_batches_tracked.item() + 1
        self.num_batches_tracked.data = np.array(batches, dtype = np.int64)
        factor = (1.0 / batches if self.momentum is None else self.momentum)
        unbiased_var = batch_var.reshape(self.num_features) * sample_count / (sample_count - 1)
        batch_mean = batch_mean.reshape(self.num_features)
        self.running_mean.data = ((1.0 - factor) * self.running_mean.data + factor * batch_mean).astype(self.dtype)
        self.running_var.data = ((1.0 - factor) * self.running_var.data + factor * unbiased_var).astype(self.dtype)

    def forward(self, x):
        if not isinstance(x, Tensor):
            x = Tensor(x)

        if not np.issubdtype(x.dtype, np.floating):
            raise TypeError('BatchNorm input must be floating point')

        if x.ndim not in self.allowed_dimensions:
            raise ValueError(f'{self.__class__.__name__} expects dimensions {self.allowed_dimensions}, received {x.ndim}')

        if x.shape[1] != self.num_features:
            raise ValueError(f'Expected {self.num_features} features, got {x.shape[1]}')

        shape = (1, self.num_features) + (1, ) * (x.ndim - 2)

        if self.training or not self.track_running_stats:
            axes = tuple(axis for axis in range(x.ndim) if axis != 1)
            sample_count = int(np.prod([x.shape[axis] for axis in axes]))

            if sample_count <= 1:
                raise ValueError('BatchNorm needs more than one value per channel to compute batch statistics')

            mean = ops.mean(x, axis = axes, keepdims = True)
            variance = ops.variance(x, axis = axes, keepdims = True)

            if self.training and self.track_running_stats:
                self._updateRunningStats(mean.data, variance.data, sample_count)

        else:
            mean = self.running_mean.reshape(shape)
            variance = self.running_var.reshape(shape)

        output = (x - mean) / ops.sqrt(variance + self.eps)

        if self.affine:
            output = output * self.weight.reshape(shape) + self.bias.reshape(shape)

        return output

    def extraRepresentation(self):
        return (f'num_features = {self.num_features}, eps = {self.eps}, momentum = {self.momentum}, '
                f'affine = {self.affine}, track_running_stats = {self.track_running_stats}')

class BatchNorm1d(_BatchNorm):
    allowed_dimensions = (2, 3)

class BatchNorm2d(_BatchNorm):
    allowed_dimensions = (4, )