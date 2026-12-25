import warnings
import numpy as np
import pytest
from Neuron.core import Tensor, operations as ops
from Neuron.nn import Sequential
from Neuron.nn.layers import (Dropout, Flatten, Identity, Linear, ReLU,
                              Sigmoid, Softmax, Tanh)


def T(x, g=True):
    return Tensor(np.array(x, dtype=np.float64), needsGradient=g)


def gradcheck(layer, a, eps=1e-6):
    x = T(a)
    out = layer(x)
    seed = np.random.default_rng(1).uniform(0.5, 1.5, out.shape)
    out.backwardPropagation(seed)
    numeric = np.zeros_like(a)
    for i in np.ndindex(a.shape):
        hi, lo = a.copy(), a.copy()
        hi[i] += eps
        lo[i] -= eps
        numeric[i] = np.sum((layer(T(hi)).data - layer(T(lo)).data) * seed) / (2 * eps)
    np.testing.assert_allclose(x.grad, numeric, atol=1e-5)


@pytest.mark.parametrize("layer", [ReLU(), Sigmoid(), Tanh(), Softmax(), Softmax(0),
                                   Identity(), Flatten(), Linear(4, 2, dtype=np.float64)])
def test_gradients(layer):
    gradcheck(layer, np.random.default_rng(0).uniform(-2, 2, (3, 4)))


def test_linear():
    layer = Linear(3, 2, rng=0)
    out = layer(np.ones((5, 3), np.float32))
    assert out.shape == (5, 2) and out.dtype == np.float32
    out.sum().backwardPropagation()
    np.testing.assert_allclose(layer.bias.grad, [5, 5])
    np.testing.assert_allclose(layer.weight.grad, np.full((2, 3), 5))
    assert layer(np.ones(3, np.float32)).shape == (2,)
    np.testing.assert_array_equal(Linear(3, 2, rng=0).weight.data, layer.weight.data)
    assert Linear(3, 2, bias=False).bias is None
    with pytest.raises(ValueError):
        layer(np.ones((2, 4)))


def test_relu_gradient_at_zero():
    x = T([-1, 0, 1])
    ReLU()(x).sum().backwardPropagation()
    np.testing.assert_allclose(x.grad, [0, 0, 1])


def test_sigmoid_large_inputs():
    x = T([-1000, 1000])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        y = Sigmoid()(x)
        y.sum().backwardPropagation()
    np.testing.assert_allclose(y.data, [0, 1])
    np.testing.assert_allclose(x.grad, [0, 0])


def test_dropout():
    x = T(np.ones(10000))
    layer = Dropout(0.25, seed=0)
    y = layer(x)
    assert set(np.round(y.data, 4)) == {0.0, 1.3333}
    assert abs(y.data.mean() - 1) < 0.05
    y.sum().backwardPropagation()
    np.testing.assert_allclose(x.grad, y.data)
    assert layer.eval()(x) is x
    assert Dropout(seed=0)(T(1.0)).shape == ()


def test_flatten_shapes():
    assert Flatten()(np.ones((2, 3, 4))).shape == (2, 12)
    assert Flatten(0)(np.ones((2, 3))).shape == (6,)
    with pytest.raises(IndexError):
        Flatten()(np.ones(3))


def test_small_network_learns_xor():
    model = Sequential(Linear(2, 8, rng=0), Tanh(), Linear(8, 1, rng=1), Sigmoid())
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], np.float32)
    target = np.array([[0], [1], [1], [0]], np.float32)
    for _ in range(2000):
        loss = ops.mean(ops.square(model(x) - target))
        model.zeroGrad()
        loss.backwardPropagation()
        for p in model.parameters():
            p.data = p.data - 0.5 * p.grad
    assert loss.item() < 0.01