import numpy as np
import pytest
from Neuron.core import Tensor
from Neuron.core.convolution import avgPool2d, conv2d, maxPool2d
from Neuron.nn import Sequential
from Neuron.nn.layers import AvgPool2d, Conv2d, Flatten, Linear, MaxPool2d, ReLU
from Neuron.nn.losses import CrossEntropyLoss
from Neuron.nn.optim import Adam

rng = np.random.default_rng(0)


def T(x):
    return Tensor(np.array(x, dtype=np.float64), needsGradient=True)


def gradcheck(fn, *arrays, eps=1e-6):
    inputs = [T(a) for a in arrays]
    out = fn(*inputs)
    seed = rng.uniform(0.5, 1.5, out.shape)
    out.backwardPropagation(seed)
    for number, a in enumerate(arrays):
        numeric = np.zeros_like(a)
        for index in np.ndindex(a.shape):
            values = []
            for sign in (1, -1):
                moved = [x.copy() for x in arrays]
                moved[number][index] += sign * eps
                values.append(np.sum(fn(*[T(x) for x in moved]).data * seed))
            numeric[index] = (values[0] - values[1]) / (2 * eps)
        np.testing.assert_allclose(inputs[number].grad, numeric, atol=1e-5)


def loops(x, w, b, stride, padding):
    """The plain definition of convolution, to compare against."""
    x = np.pad(x, ((0, 0), (0, 0), (padding[0],) * 2, (padding[1],) * 2))
    height = (x.shape[2] - w.shape[2]) // stride[0] + 1
    width = (x.shape[3] - w.shape[3]) // stride[1] + 1
    out = np.zeros((len(x), len(w), height, width))
    for n, o, i, j in np.ndindex(out.shape):
        top, left = i * stride[0], j * stride[1]
        patch = x[n, :, top:top + w.shape[2], left:left + w.shape[3]]
        out[n, o, i, j] = np.sum(patch * w[o]) + b[o]
    return out


SETTINGS = [((1, 1), (0, 0)), ((1, 1), (1, 1)), ((2, 2), (0, 0)), ((2, 3), (1, 0))]


@pytest.mark.parametrize("stride,padding", SETTINGS)
@pytest.mark.parametrize("kernel", [(1, 1), (3, 3), (2, 3)])
def test_conv(kernel, stride, padding):
    x, w, b = rng.normal(size=(2, 2, 6, 7)), rng.normal(size=(3, 2, *kernel)), rng.normal(size=3)
    out = conv2d(x, w, b, stride, padding)
    np.testing.assert_allclose(out.data, loops(x, w, b, stride, padding))
    gradcheck(lambda *a: conv2d(*a, stride=stride, padding=padding), x, w, b)


@pytest.mark.parametrize("pool", [maxPool2d, avgPool2d])
@pytest.mark.parametrize("kernel,stride,padding", [
    (2, None, 0), (3, 1, 1), (3, 2, 0), ((2, 3), (1, 2), (1, 1))])
def test_pool_gradients(pool, kernel, stride, padding):
    gradcheck(lambda x: pool(x, kernel, stride, padding), rng.normal(size=(2, 2, 5, 6)))


def test_pool_values():
    x = np.arange(16.0).reshape(1, 1, 4, 4)
    assert maxPool2d(x, 2).data.tolist() == [[[[5, 7], [13, 15]]]]
    assert avgPool2d(x, 2).data.tolist() == [[[[2.5, 4.5], [10.5, 12.5]]]]
    assert maxPool2d(-x - 1, 2, padding=1).data.max() == -1


def test_max_pool_tie():
    x = T(np.ones((1, 1, 2, 2)))
    maxPool2d(x, 2).sum().backwardPropagation()
    assert x.grad.tolist() == [[[[1, 0], [0, 0]]]]

def test_layers():
    layer = Conv2d(3, 4, 3, padding=1, rng=0)
    out = layer(np.ones((2, 3, 5, 5), np.float32))
    assert out.shape == (2, 4, 5, 5) and out.dtype == np.float32
    assert [n for n, _ in layer.namedParameters()] == ["weight", "bias"]
    assert Conv2d(1, 1, 3, bias=False).bias is None
    assert MaxPool2d(2)(out).shape == AvgPool2d(2)(out).shape == (2, 4, 2, 2)
    assert "Conv2d" in repr(layer)


@pytest.mark.parametrize("make,error", [
    (lambda: Conv2d(0, 1, 3), ValueError), (lambda: Conv2d(1, 1, 0), ValueError),
    (lambda: Conv2d(1, 1, 3, stride=1.5), TypeError),
    (lambda: Conv2d(1, 1, 3)(np.ones((1, 1, 2, 2), np.float32)), ValueError),
    (lambda: Conv2d(2, 1, 1)(np.ones((1, 1, 2, 2), np.float32)), ValueError),
    (lambda: Conv2d(1, 1, 1)(np.ones((2, 2), np.float32)), ValueError),
    (lambda: maxPool2d(np.ones((1, 1, 4, 4)), 2, padding=2), ValueError)])
def test_bad_arguments(make, error):
    with pytest.raises(error):
        make()


def test_cnn_learns_line_direction():
    x = np.zeros((16, 1, 8, 8), np.float32)
    for i in range(8):
        x[i, 0, i, :] = 1
        x[8 + i, 0, :, i] = 1
    y = np.repeat([0, 1], 8)
    model = Sequential(Conv2d(1, 4, 3, padding=1, rng=0), ReLU(), MaxPool2d(2),
                       Flatten(), Linear(64, 2, rng=1))
    optimizer, criterion = Adam(model, lr=0.02), CrossEntropyLoss()
    for _ in range(150):
        optimizer.zeroGrad()
        criterion(model(x), y).backwardPropagation()
        optimizer.step()
    np.testing.assert_array_equal(model(x).data.argmax(1), y)