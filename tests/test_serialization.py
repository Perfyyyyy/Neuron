import numpy as np
import pytest
from Neuron.core import Tensor
from Neuron.nn.losses import MSELoss
from Neuron.nn import Sequential
from Neuron.nn.layers import Linear, Tanh
from Neuron.nn.optim import SGD, Adam
from Neuron.serialization import (load, loadCheckpoint, loadModel, save,
                                  saveCheckpoint, saveModel)

X = np.random.default_rng(0).normal(size=(8, 3)).astype(np.float32)
Y = np.ones((8, 1), np.float32)


def network(seed=0):
    return Sequential(Linear(3, 4, rng=seed), Tanh(), Linear(4, 1, rng=seed + 1))


def train(model, optimizer, steps):
    for _ in range(steps):
        optimizer.zeroGrad()
        MSELoss()(model(X), Y).backwardPropagation()
        optimizer.step()


def test_round_trip(tmp_path):
    data = {"a": np.arange(3), "t": Tensor([1.5]), "n": None, "tup": (1, 2.5),
            "list": [True, "x", {"f": np.float32(2)}], "scalar": np.array(7.0)}
    save(data, tmp_path / "f.npz")
    out = load(tmp_path / "f.npz")
    np.testing.assert_array_equal(out["a"], data["a"])
    assert out["a"].dtype == data["a"].dtype and out["scalar"].shape == ()
    assert out["n"] is None and out["tup"] == (1, 2.5) and out["t"][0] == 1.5
    assert out["list"] == [True, "x", {"f": 2.0}]


def test_model(tmp_path):
    a, b = network(0), network(5)
    path = tmp_path / "models" / "net.npz"
    saveModel(a, path)
    assert loadModel(b, path) == ([], [])
    np.testing.assert_array_equal(a(X).data, b(X).data)


@pytest.mark.parametrize("cls,kwargs", [(SGD, {"momentum": 0.9}), (Adam, {})])
def test_resume_matches_uninterrupted_training(tmp_path, cls, kwargs):
    a = network()
    first = cls(a, lr=0.05, **kwargs)
    train(a, first, 3)
    saveCheckpoint(tmp_path / "c.npz", a, first, epoch=3)

    b = network(9)
    second = cls(b, lr=0.5, **kwargs)
    assert loadCheckpoint(tmp_path / "c.npz", b, second) == {"epoch": 3}
    train(a, first, 3)
    train(b, second, 3)
    np.testing.assert_allclose(a(X).data, b(X).data)


def test_wrong_model_is_left_alone(tmp_path):
    saveModel(network(), tmp_path / "m.npz")
    other = Sequential(Linear(3, 5))
    before = other.stateDict()["0.weight"]
    with pytest.raises(KeyError):
        loadModel(other, tmp_path / "m.npz")
    np.testing.assert_array_equal(other.stateDict()["0.weight"], before)


def test_failed_save_keeps_old_file(tmp_path, monkeypatch):
    path = tmp_path / "f.npz"
    save({"v": 1}, path)

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(np, "savez", fail)
    with pytest.raises(OSError):
        save({"v": 2}, path)
    assert load(path) == {"v": 1} and list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("bad", [object(), {1: 2}, {1, 2}, np.array([None])])
def test_unsupported_types(tmp_path, bad):
    with pytest.raises(TypeError):
        save(bad, tmp_path / "f.npz")


def test_foreign_file(tmp_path):
    np.savez(tmp_path / "f.npz", a=np.ones(1))
    with pytest.raises(ValueError):
        load(tmp_path / "f.npz")


def test_model_file_is_not_a_checkpoint(tmp_path):
    saveModel(network(), tmp_path / "m.npz")
    with pytest.raises(ValueError):
        loadCheckpoint(tmp_path / "m.npz", network())