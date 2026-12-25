import numpy as np
import pytest
from Neuron.data import DataLoader, TensorDataset, randomSplit
from Neuron.nn.losses import CrossEntropyLoss, MSELoss
from Neuron.nn import Sequential
from Neuron.nn.layers import Dropout, Linear, ReLU
from Neuron.nn.optim import Adam
from Neuron.training import (Trainer, accuracy, binaryAccuracy, evaluate,
                             meanAbsoluteError, meanSquaredError)
from Neuron.utils import getLogger, seedEverything, spawnSeeds


def setup(lr=0.01):
    x = np.random.default_rng(0).uniform(-1, 1, (400, 2)).astype(np.float32)
    y = (x[:, 0] * x[:, 1] > 0).astype(np.int64)
    train, valid = randomSplit(TensorDataset(x, y), [320, 80], seed=0)
    model = Sequential(Linear(2, 32, rng=0), ReLU(), Linear(32, 2, rng=1))
    trainer = Trainer(model, Adam(model, lr=lr), CrossEntropyLoss(), {"accuracy": accuracy})
    return trainer, DataLoader(train, 32, shuffle=True, seed=0), DataLoader(valid, 32)


def test_metrics():
    assert accuracy([[2, 1], [0, 3]], [0, 0]) == 0.5
    assert binaryAccuracy([0.9, 0.2, 0.7], [1, 0, 0]) == pytest.approx(2 / 3)
    assert meanSquaredError([1.0, 3.0], [0.0, 0.0]) == 5
    assert meanAbsoluteError([1.0, -3.0], [0.0, 0.0]) == 2
    with pytest.raises(ValueError):
        meanSquaredError([1], [[1]])


@pytest.mark.parametrize("reduction,expected", [("mean", 9.0), ("sum", 9.0)])
def test_evaluate_weights_batches_by_size(reduction, expected):
    model = Sequential()
    data = TensorDataset(np.array([[1.0], [1.0], [5.0], [3.0], [3.0]]), np.zeros((5, 1)))
    out = evaluate(model, DataLoader(data, 2), MSELoss(reduction))
    assert out["loss"] == pytest.approx(expected)


def test_evaluate_restores_modes():
    model = Sequential(Dropout(0.5), Linear(2, 2))
    model[1].eval()
    evaluate(model, DataLoader(TensorDataset(np.ones((2, 2)), np.ones((2, 2))), 2))
    assert model.training and model[0].training and not model[1].training


def test_fit_learns(tmp_path):
    trainer, train, valid = setup()
    history = trainer.fit(train, valid, epochs=30, checkpoint_path=tmp_path / "best.npz")
    assert len(history) == 30 and history[-1]["valid_accuracy"] > 0.9
    best = trainer.best_loss
    fresh, _, _ = setup()
    fresh.load(tmp_path / "best.npz")
    assert fresh.evaluate(valid)["loss"] == pytest.approx(best)
    assert fresh.best_loss == best and fresh.epoch > 0


def test_early_stopping():
    trainer, train, valid = setup(lr=1e-12)
    trainer.best_loss = 0.0
    assert len(trainer.fit(train, valid, epochs=20, patience=3)) == 3


def test_stops_on_nan():
    model = Sequential(Linear(1, 1))
    trainer = Trainer(model, Adam(model), MSELoss())
    data = TensorDataset(np.array([[np.nan]]), np.zeros((1, 1)))
    before = model[0].weight.numpy()
    with pytest.raises(FloatingPointError):
        trainer.fit(DataLoader(data))
    np.testing.assert_array_equal(model[0].weight.data, before)


def test_bad_arguments():
    trainer, train, _ = setup()
    with pytest.raises(ValueError):
        trainer.fit(train, epochs=0)
    with pytest.raises(ValueError):
        trainer.fit(train, patience=2)


def test_seeds():
    a = seedEverything(1).random(3)
    first = np.random.rand()
    np.testing.assert_array_equal(seedEverything(1).random(3), a)
    assert np.random.rand() == first
    assert spawnSeeds(1, 3) == spawnSeeds(1, 3) and len(set(spawnSeeds(1, 3))) == 3


def test_logger_has_no_duplicate_lines(tmp_path):
    path = tmp_path / "log.txt"
    getLogger("test", file=path)
    logger = getLogger("test", file=path)
    logger.info("hello")
    assert path.read_text().count("hello") == 1
    getLogger("test")