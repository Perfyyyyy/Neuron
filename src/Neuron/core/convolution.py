import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .operations import accumulateGrad, createResult, ensureTensor


def toPair(value, name, minimum):
    pair = tuple(value) if isinstance(value, (tuple, list)) else (value, value)
    if len(pair) != 2 or any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in pair):
        raise TypeError(f'{name} must be an integer or a pair of integers')
    if min(pair) < minimum:
        raise ValueError(f'{name} must be at least {minimum}')
    return int(pair[0]), int(pair[1])

def _checkInput(x, kernel, padding):
    if x.ndim != 4:
        raise ValueError(f'Expected (batch, channels, height, width), got shape {x.shape}')
    if not np.issubdtype(x.dtype, np.floating):
        raise TypeError('Input must be floating point')
    if any(size + 2 * p < k for size, k, p in zip(x.shape[2:], kernel, padding)):
        raise ValueError('Kernel is larger than the padded input')

def _windows(data, kernel, stride, padding, fill = 0):
    ph, pw = padding
    if ph or pw:
        data = np.pad(data, ((0, 0), (0, 0), (ph, ph), (pw, pw)), constant_values = fill)
    windows = sliding_window_view(data, kernel, axis = (2, 3))
    return windows[:, :, ::stride[0], ::stride[1]]

def _scatter(piece, kernel, outSize, shape, stride, padding, dtype):
    batch, channels, height, width = shape
    (outH, outW), (sh, sw), (ph, pw) = outSize, stride, padding
    gradient = np.zeros((batch, channels, height + 2 * ph, width + 2 * pw), dtype = dtype)

    for i in range(kernel[0]):
        for j in range(kernel[1]):
            gradient[:, :, i:i + outH * sh:sh, j:j + outW * sw:sw] += piece(i, j)
    return gradient[:, :, ph:ph + height, pw:pw + width]

def conv2d(x, weight, bias = None, stride = 1, padding = 0):
    x, weight = ensureTensor(x), ensureTensor(weight)
    if weight.ndim != 4:
        raise ValueError('weight must have 4 dimensions')
    stride = toPair(stride, 'stride', 1)
    padding = toPair(padding, 'padding', 0)
    kernel = weight.shape[2:]
    _checkInput(x, kernel, padding)
    if x.shape[1] != weight.shape[1]:
        raise ValueError(f'Expected {weight.shape[1]} input channels, got {x.shape[1]}')

    windows = _windows(x.data, kernel, stride, padding)
    batch, _, outH, outW = windows.shape[:4]
    outChannels = weight.shape[0]
    columns = windows.transpose(0, 2, 3, 1, 4, 5).reshape(batch * outH * outW, -1)
    filters = weight.data.reshape(outChannels, -1)
    data = (columns @ filters.T).reshape(batch, outH, outW, outChannels).transpose(0, 3, 1, 2)
    parents = [x, weight]

    if bias is not None:
        bias = ensureTensor(bias)
        if bias.shape != (weight.shape[0], ):
            raise ValueError('bias must have shape (outChannels,)')
        data = data + bias.data[:, None, None]
        parents.append(bias)

    def backwardsFunc(grad):
        rows = grad.transpose(0, 2, 3, 1).reshape(-1, outChannels)
        if weight.needsGradient:
            accumulateGrad(weight, (rows.T @ columns).reshape(weight.shape))
        if bias is not None and bias.needsGradient:
            accumulateGrad(bias, grad.sum(axis = (0, 2, 3)))
        if x.needsGradient:
            perWindow = (rows @ filters).reshape(batch, outH, outW, x.shape[1], *kernel)
            accumulateGrad(x, _scatter(lambda i, j: perWindow[..., i, j].transpose(0, 3, 1, 2),
                                       kernel, grad.shape[2:], x.shape, stride, padding, x.dtype))

    return createResult(data, 'conv2d', parents, backwardsFunc)


def _poolArguments(x, kernel_size, stride, padding):
    x = ensureTensor(x)
    kernel = toPair(kernel_size, 'kernel_size', 1)
    stride = kernel if stride is None else toPair(stride, 'stride', 1)
    padding = toPair(padding, 'padding', 0)
    if any(p > k // 2 for p, k in zip(padding, kernel)):
        raise ValueError('padding can be at most half the kernel size')
    _checkInput(x, kernel, padding)
    return x, kernel, stride, padding

def maxPool2d(x, kernel_size, stride = None, padding = 0):
    x, kernel, stride, padding = _poolArguments(x, kernel_size, stride, padding)
    windows = _windows(x.data, kernel, stride, padding, fill = -np.inf)
    flat = windows.reshape(*windows.shape[:4], -1)
    best = flat.argmax(axis = -1)
    data = np.take_along_axis(flat, best[..., None], axis = -1)[..., 0]

    def backwardsFunc(grad):
        accumulateGrad(x, _scatter(lambda i, j: grad * (best == i * kernel[1] + j),
                                   kernel, grad.shape[2:], x.shape, stride, padding, x.dtype))

    return createResult(data, 'maxPool2d', (x, ), backwardsFunc)


def avgPool2d(x, kernel_size, stride = None, padding = 0):
    x, kernel, stride, padding = _poolArguments(x, kernel_size, stride, padding)
    data = _windows(x.data, kernel, stride, padding).mean(axis = (4, 5))

    def backwardsFunc(grad):
        share = grad / (kernel[0] * kernel[1])
        accumulateGrad(x, _scatter(lambda i, j: share, kernel, grad.shape[2:], x.shape,
                                   stride, padding, x.dtype))

    return createResult(data, 'avgPool2d', (x, ), backwardsFunc)