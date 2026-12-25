import numpy as np
import pytest
from Neuron.core import Tensor
from Neuron.nn import Sequential
from Neuron.nn.layers import BatchNorm1d, BatchNorm2d
from Neuron.serialization import loadModel, saveModel

SHAPES = [(BatchNorm1d, (5, 3)), (BatchNorm1d, (4, 3, 5)), (BatchNorm2d, (4, 3, 2, 5))]


def data(shape, seed=0):
    return np.random.default_rng(seed).normal(2, 3, shape)


@pytest.mark.parametrize("cls,shape", SHAPES)
def test_training_and_eval_match_numpy(cls, shape):
    layer, x = cls(3, dtype=np.float64), data(shape)
    axes = tuple(a for a in range(x.ndim) if a != 1)
    mean, var = x.mean(axes, keepdims=True), x.var(axes, keepdims=True)
    np.testing.assert_allclose(layer(x).data, (x - mean) / np.sqrt(var + 1e-5))
    np.testing.assert_allclose(layer.running_mean.data, 0.1 * mean.ravel())
    np.testing.assert_allclose(layer.running_var.data, 0.9 + 0.1 * x.var(axes, ddof=1))

    layer.eval()
    shaped = [1, 3] + [1] * (x.ndim - 2)
    expected = (x - layer.running_mean.data.reshape(shaped)) / np.sqrt(
        layer.running_var.data.reshape(shaped) + 1e-5)
    np.testing.assert_allclose(layer(x).data, expected)
    assert layer.num_batches_tracked.item() == 1


@pytest.mark.parametrize("cls,shape", SHAPES)
@pytest.mark.parametrize("training", [True, False])
def test_gradients(cls, shape, training):
    layer = cls(3, dtype=np.float64).train(training)
    layer.weight.data = np.array([0.5, 2.0, -1.0])
    layer.bias.data = np.array([1.0, 0.0, -1.0])
    values, seed = data(shape), data(shape, 1)
    x = Tensor(values, needsGradient=True)
    layer(x).backwardPropagation(seed)

    def total(array):
        return np.sum(layer(array).data * seed)

    for target, gradient in [(None, x.grad), (layer.weight, layer.weight.grad),
                             (layer.bias, layer.bias.grad)]:
        original = values if target is None else target.numpy()
        numeric = np.zeros_like(original)
        for i in np.ndindex(original.shape):
            results = []
            for step in (1e-6, -1e-6):
                moved = original.copy()
                moved[i] += step
                if target is None:
                    results.append(total(moved))
                else:
                    target.data = moved
                    results.append(total(values))
                    target.data = original
            numeric[i] = (results[0] - results[1]) / 2e-6
        np.testing.assert_allclose(gradient, numeric, atol=1e-4)


def test_cumulative_average():
    layer = BatchNorm1d(3, momentum=None, dtype=np.float64)
    a, b = data((5, 3), 1), data((5, 3), 2)
    layer(a)
    layer(b)
    np.testing.assert_allclose(layer.running_mean.data, (a.mean(0) + b.mean(0)) / 2)


def test_save_load_and_reset(tmp_path):
    a, b = Sequential(BatchNorm1d(3)), Sequential(BatchNorm1d(3))
    a(data((8, 3)).astype(np.float32))
    saveModel(a, tmp_path / "m.npz")
    loadModel(b, tmp_path / "m.npz")
    np.testing.assert_array_equal(a[0].running_mean.data, b[0].running_mean.data)
    assert b[0].num_batches_tracked.item() == 1
    b[0].resetParameters()
    assert b[0].num_batches_tracked.item() == 0 and b[0].running_mean.tolist() == [0, 0, 0]


def test_options_and_float32():
    layer = BatchNorm1d(3, affine=False, track_running_stats=False)
    out = layer.eval()(data((4, 3)).astype(np.float32))
    assert out.dtype == np.float32 and layer.stateDict() == {}
    assert BatchNorm1d(3)(data((4, 3)).astype(np.float32)).dtype == np.float32


@pytest.mark.parametrize("make,error", [
    (lambda: BatchNorm1d(0), ValueError), (lambda: BatchNorm1d(2.0), TypeError),
    (lambda: BatchNorm1d(2, eps=0), ValueError), (lambda: BatchNorm1d(2, momentum=2), ValueError),
    (lambda: BatchNorm1d(3)(data((1, 3))), ValueError),
    (lambda: BatchNorm1d(2)(data((4, 3))), ValueError),
    (lambda: BatchNorm2d(3)(data((4, 3))), ValueError),
    (lambda: BatchNorm1d(3)(np.ones((4, 3), int)), TypeError)])
def test_bad_input(make, error):
    with pytest.raises(error):
        make()