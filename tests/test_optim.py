import numpy as np
import pytest
from Neuron.core import Tensor
from Neuron.nn.losses import MSELoss
from Neuron.nn import Parameter, Sequential
from Neuron.nn.layers import Linear, Tanh
from Neuron.nn.optim import SGD, Adam

GRADS = [np.array([0.5, -2.0]), np.array([0.1, 3.0]), np.array([-1.0, 0.2])]
START = np.array([1.0, -1.0])


def run(cls, **kwargs):
    p = Parameter(START.copy())
    opt = cls([p], **kwargs)
    for g in GRADS:
        p.grad = g
        opt.step()
    return p.data


@pytest.mark.parametrize("momentum,dampening,nesterov,wd", [
    (0, 0, False, 0), (0, 0, False, 0.1), (0.9, 0, False, 0),
    (0.9, 0.2, False, 0.1), (0.9, 0, True, 0)])
def test_sgd_matches_reference(momentum, dampening, nesterov, wd):
    w, v = START.copy(), None
    for g in GRADS:
        g = g + wd * w
        if momentum:
            v = g if v is None else momentum * v + (1 - dampening) * g
            g = g + momentum * v if nesterov else v
        w = w - 0.1 * g
    got = run(SGD, lr=0.1, momentum=momentum, dampening=dampening,
              nesterov=nesterov, weight_decay=wd)
    np.testing.assert_allclose(got, w)


@pytest.mark.parametrize("wd", [0, 0.1])
def test_adam_matches_reference(wd):
    w, m, v = START.copy(), 0, 0
    for t, g in enumerate(GRADS, 1):
        g = g + wd * w
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g ** 2
        w = w - 0.1 * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    np.testing.assert_allclose(run(Adam, lr=0.1, weight_decay=wd), w)


@pytest.mark.parametrize("cls,kwargs", [(SGD, {"momentum": 0.9}), (Adam, {})])
def test_state_round_trip(cls, kwargs):
    a, b = Parameter(np.ones(2)), Parameter(np.ones(2))
    first = cls([a, b], lr=0.1, **kwargs)
    a.grad = np.ones(2)
    first.step()
    c, d = Parameter(a.numpy()), Parameter(b.numpy())
    second = cls([c, d], lr=0.5, **kwargs).loadStateDict(first.stateDict())
    assert second.lr == 0.1 and len(first.stateDict()) > 1
    for p, opt in ((a, first), (c, second)):
        p.grad = np.ones(2)
        opt.step()
    np.testing.assert_allclose(c.data, a.data)


@pytest.mark.parametrize("cls", [SGD, Adam])
def test_zero_grad(cls):
    p = Parameter(np.ones(2))
    opt = cls([p, p])
    assert len(opt.parameters) == 1
    p.grad = np.ones(2)
    assert opt.zeroGrad(set_to_none=False) is opt
    np.testing.assert_array_equal(p.grad, [0, 0])
    opt.zeroGrad()
    assert p.grad is None
    opt.step()
    np.testing.assert_array_equal(p.data, [1, 1])


@pytest.mark.parametrize("cls,lr", [(SGD, 0.2), (Adam, 0.05)])
def test_trains_xor(cls, lr):
    model = Sequential(Linear(2, 8, rng=0), Tanh(), Linear(8, 1, rng=1))
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], np.float32)
    y = np.array([[0], [1], [1], [0]], np.float32)
    opt, criterion = cls(model, lr=lr), MSELoss()
    for _ in range(1000):
        loss = criterion(model(x), y)
        opt.zeroGrad()
        loss.backwardPropagation()
        opt.step()
    assert loss.item() < 0.01