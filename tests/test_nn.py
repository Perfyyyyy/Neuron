import numpy as np
import pytest
from Neuron.core import Tensor
from Neuron.nn import Module, ModuleList, Parameter, Sequential


class Scale(Module):
    def __init__(self, value=2.0):
        super().__init__()
        self.w = Parameter([float(value)])

    def forward(self, x):
        return x * self.w


class Add(Module):
    def forward(self, x):
        return x + 1


def test_parameter():
    p = Parameter(Tensor([1.0]))
    assert p.needsGradient and repr(p).startswith("Parameter(")
    with pytest.raises(TypeError):
        Parameter([1])


def test_registration_and_backward():
    m = Sequential(Scale(2), Scale(3))
    assert [n for n, _ in m.namedParameters()] == ["0.w", "1.w"]
    m(Tensor([1.0])).sum().backwardPropagation()
    assert [p.grad.item() for p in m.parameters()] == [3, 2]
    m.zeroGrad(set_to_none=False)
    assert [p.grad.item() for p in m.parameters()] == [0, 0]
    m.zeroGrad()
    assert all(p.grad is None for p in m.parameters())


def test_shared_parameters_listed_once():
    s = Scale()
    m = Sequential(s, s)
    assert len(list(m.parameters())) == 1
    assert len(m.stateDict()) == 2


def test_replacing_a_layer_keeps_order():
    m = Sequential(Scale(2), Add())
    setattr(m, "0", Scale(5))
    assert m(Tensor([1.0])).item() == 6


def test_sequential_forms():
    assert len(Sequential([Add(), Add()])) == 2
    m = Sequential({"a": Scale(), "b": Add()})
    assert m["a"] is m[0] and len(m[1:]) == 1
    m.append(Add())
    assert len(m) == 3


def test_module_list():
    a, b, c = Add(), Scale(), Add()
    m = ModuleList([a, c])
    m.insert(1, b)
    assert list(m) == [a, b, c] and len(list(m.parameters())) == 1
    del m[1]
    assert list(m) == [a, c] and not list(m.parameters())
    m[0] = b
    assert list(m) == [b, c]
    del m[0]
    del m[0]
    assert len(m) == 0


def test_state_dict_round_trip():
    a, b = Sequential(Scale(2)), Sequential(Scale(7))
    b.loadStateDict(a.stateDict())
    assert b[0].w.item() == 2


def test_bad_state_changes_nothing():
    m = Sequential(Scale(2), Scale(3))
    with pytest.raises(ValueError):
        m.loadStateDict({"0.w": np.array([9.0]), "1.w": np.ones(2)})
    with pytest.raises(KeyError):
        m.loadStateDict({"0.w": np.array([9.0])})
    assert m[0].w.item() == 2
    assert m.loadStateDict({"0.w": np.array([9.0])}, strict=False) == (["1.w"], [])


def test_train_eval_apply_repr():
    m = Sequential(Scale(), Add())
    m.eval()
    assert not any(x.training for x in m.modules())
    m.train()
    assert all(x.training for x in m.modules())
    seen = []
    m.apply(seen.append)
    assert len(seen) == 3 and "(0): Scale()" in repr(m)


def test_needs_super_init():
    class Broken(Module):
        def __init__(self):
            self.w = Parameter([1.0])

    with pytest.raises(AttributeError):
        Broken()


def test_forward_must_be_defined():
    with pytest.raises(NotImplementedError):
        Module()(1)