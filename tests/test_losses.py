import numpy as np
import pytest
from Neuron.core import Tensor
from Neuron.nn.losses import CrossEntropyLoss, L1Loss, MAELoss, MSELoss
from Neuron.nn import Sequential
from Neuron.nn.layers import Linear, ReLU


def T(x):
    return Tensor(np.array(x, dtype=np.float64), needsGradient=True)


@pytest.mark.parametrize("loss,value,grad", [
    (MSELoss(), 2.5, [1.0, -2.0]), (L1Loss(), 1.5, [0.5, -0.5]),
    (MSELoss("sum"), 5.0, [2.0, -4.0]), (MAELoss("sum"), 3.0, [1.0, -1.0])])
def test_regression_losses(loss, value, grad):
    x = T([1, -2])
    out = loss(x, np.zeros(2))
    assert out.item() == value
    out.backwardPropagation()
    np.testing.assert_allclose(x.grad, grad)


@pytest.mark.parametrize("loss", [MSELoss(), L1Loss()])
def test_shape_mismatch(loss):
    with pytest.raises(ValueError):
        loss(T([1, 2]), np.zeros((2, 1)))


@pytest.mark.parametrize("shape", [(3,), (4, 3), (2, 5, 3)])
def test_cross_entropy(shape):
    rng = np.random.default_rng(0)
    logits = rng.normal(size=shape)
    target = np.asarray(rng.integers(0, 3, shape[:-1]))
    probs = np.exp(logits) / np.exp(logits).sum(-1, keepdims=True)
    onehot = np.eye(3)[target]
    expected = -(np.log(probs) * onehot).sum(-1)

    none = CrossEntropyLoss("none")(T(logits), target)
    assert none.shape == shape[:-1]
    np.testing.assert_allclose(none.data, expected)

    x = T(logits)
    CrossEntropyLoss()(x, target).backwardPropagation()
    np.testing.assert_allclose(x.grad, (probs - onehot) / max(target.size, 1))


def test_cross_entropy_large_logits():
    x = T([[1000, -1000]])
    loss = CrossEntropyLoss()(x, [1])
    loss.backwardPropagation()
    assert loss.item() == 2000
    np.testing.assert_allclose(x.grad, [[1, -1]])


@pytest.mark.parametrize("target,error", [([2], ValueError), ([-1], ValueError),
                                          ([0.0], TypeError), ([0, 1], ValueError)])
def test_cross_entropy_bad_targets(target, error):
    with pytest.raises(error):
        CrossEntropyLoss()(T([[1, 2]]), target)


def test_bad_reduction():
    with pytest.raises(ValueError):
        MSELoss("avg")


def test_classifier_learns():
    model = Sequential(Linear(2, 16, rng=0), ReLU(), Linear(16, 2, rng=1))
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], np.float32)
    y = np.array([0, 1, 1, 0])
    criterion = CrossEntropyLoss()
    for _ in range(1000):
        loss = criterion(model(x), y)
        model.zeroGrad()
        loss.backwardPropagation()
        for p in model.parameters():
            p.data = p.data - 0.2 * p.grad
    np.testing.assert_array_equal(model(x).data.argmax(1), y)