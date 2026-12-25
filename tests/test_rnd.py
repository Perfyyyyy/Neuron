import numpy as np
import pytest
from Neuron.core import Tensor
from Neuron.data import (DataLoader, Dataset, RandomHorizontalFlip, TensorDataset,
                         defaultCollate, randomSplit)
from Neuron.nn.losses import MSELoss
from Neuron.nn import Module, Parameter, Sequential
from Neuron.nn.layers import Dropout, Linear
from Neuron.nn.optim import Adam
from Neuron.serialization import loadModel, saveModel
from Neuron.training import Trainer, evaluate


class Dicts(Dataset):
    def __init__(self, keys=("inputs", "targets")):
        self.keys = keys

    def __len__(self):
        return 4

    def __getitem__(self, i):
        return {key: np.ones(1, np.float32) for key in self.keys}


def test_dictionary_batches_train_and_evaluate():
    model = Sequential(Linear(1, 1, rng=0))
    trainer = Trainer(model, Adam(model), MSELoss())
    assert len(trainer.fit(DataLoader(Dicts(), 2), DataLoader(Dicts(), 2))) == 1


def test_wrong_keys_are_rejected():
    with pytest.raises(ValueError):
        evaluate(Sequential(), DataLoader(Dicts(("x", "y")), 2))


@pytest.mark.parametrize("samples", [
    [(1, 2, 3), (4, 5)], [(1, 2), (3, 4, 5)], [{"a": 1}, {"a": 2, "b": 3}], [(1,), 2]])
def test_mismatched_samples(samples):
    with pytest.raises(ValueError):
        defaultCollate(samples)


class Counter(Module):
    def __init__(self):
        super().__init__()
        self.registerBuffer("mean", np.zeros(2, np.float32))
        self.w = Parameter(np.ones(2, np.float32))

    def forward(self, x):
        self.mean = self.mean.data + 1
        return x * self.w


def test_buffers_are_saved_but_not_trained(tmp_path):
    a, b = Sequential(Counter()), Sequential(Counter())
    a(Tensor(np.ones(2, np.float32)))
    assert list(a.stateDict()) == ["0.w", "0.mean"]
    assert [name for name, _ in a.namedBuffers()] == ["0.mean"]
    assert len(list(a.parameters())) == 1 and not a[0].mean.needsGradient
    saveModel(a, tmp_path / "m.npz")
    loadModel(b, tmp_path / "m.npz")
    assert b[0].mean.tolist() == [1, 1]


def test_buffer_name_clashes():
    with pytest.raises(KeyError):
        Counter().registerBuffer("w", np.ones(1))


def make():
    x = np.random.default_rng(0).normal(size=(40, 4)).astype(np.float32)
    data = TensorDataset(x, x[:, :1], transform=RandomHorizontalFlip(seed=1))
    train, _ = randomSplit(data, [32, 8], seed=0)
    model = Sequential(Linear(4, 8, rng=0), Dropout(0.5, seed=2), Linear(8, 1, rng=1))
    trainer = Trainer(model, Adam(model, lr=0.01), MSELoss())
    return trainer, DataLoader(train, 8, shuffle=True, seed=3)


def test_resume_is_exact(tmp_path):
    full, loader = make()
    full.fit(loader, epochs=4)

    first, loader = make()
    first.fit(loader, epochs=2, checkpoint_path=tmp_path / "c.npz")

    second, loader = make()
    second.load(tmp_path / "c.npz", loader)
    second.fit(loader, epochs=2)

    for a, b in zip(full.model.parameters(), second.model.parameters()):
        np.testing.assert_array_equal(a.data, b.data)