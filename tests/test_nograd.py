import numpy as np
import pytest
from Neuron.core import Tensor, noGrad, isGradEnabled
from Neuron.core.convolution import conv2d


def T():
    return Tensor(np.ones(2), needsGradient=True)


def test_no_graph_is_built():
    x = T()
    with noGrad():
        y = (x * 2).sum()
        z = conv2d(np.ones((1, 1, 2, 2)), Tensor(np.ones((1, 1, 1, 1)), needsGradient=True))
    assert not y.needsGradient and y._prev == () and not z.needsGradient
    with pytest.raises(RuntimeError):
        y.backwardPropagation()
    assert x.needsGradient and (x * 2).needsGradient


def test_nesting_and_errors_restore_the_mode():
    with noGrad():
        with noGrad():
            pass
        assert not isGradEnabled()
    with pytest.raises(KeyError):
        with noGrad():
            raise KeyError
    assert isGradEnabled()


def test_decorator():
    @noGrad()
    def double(x):
        return x * 2

    assert not double(T()).needsGradient and not double(T()).needsGradient
    assert isGradEnabled()


def test_graph_made_before_the_block_still_works():
    x = T()
    y = (x * 3).sum()
    with noGrad():
        y.backwardPropagation()
    assert x.grad.tolist() == [3, 3]