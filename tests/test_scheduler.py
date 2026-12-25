import numpy as np
import pytest
from Neuron.data import DataLoader, TensorDataset
from Neuron.nn import (Adam, CosineAnnealingLR, ExponentialLR, Linear, MSELoss, Parameter,
                       ReduceLROnPlateau, SGD, Sequential, StepLR)
from Neuron.training import Trainer


def optimizer(lr=1.0):
    return SGD([Parameter(np.ones(1))], lr=lr)


def rates(scheduler, count):
    out = [scheduler.optimizer.lr]
    for _ in range(count):
        out.append(scheduler.step().optimizer.lr)
    return out


def test_step_and_exponential():
    assert rates(StepLR(optimizer(), 2, 0.5), 4) == [1, 1, 0.5, 0.5, 0.25]
    assert rates(ExponentialLR(optimizer(), 0.5), 2) == [1, 0.5, 0.25]


def test_cosine():
    np.testing.assert_allclose(rates(CosineAnnealingLR(optimizer(), 2, 0.2), 3), [1, 0.6, 0.2, 0.2])


def test_plateau():
    scheduler = ReduceLROnPlateau(optimizer(), factor=0.5, patience=1, min_lr=0.3)
    seen = [scheduler.step(m).optimizer.lr for m in [3, 2, 2, 2, 2, 2]]
    assert seen == [1, 1, 1, 0.5, 0.5, 0.3]
    with pytest.raises(ValueError):
        scheduler.step(np.nan)


@pytest.mark.parametrize("make", [
    lambda o: StepLR(o, 0), lambda o: StepLR(o, 1, 0), lambda o: ExponentialLR(o, -1),
    lambda o: CosineAnnealingLR(o, 5, 2.0), lambda o: ReduceLROnPlateau(o, factor=1)])
def test_bad_arguments(make):
    with pytest.raises(ValueError):
        make(optimizer())


def make(kind):
    x = np.random.default_rng(0).normal(size=(32, 3)).astype(np.float32)
    data = TensorDataset(x, x[:, :1])
    model = Sequential(Linear(3, 1, rng=0))
    adam = Adam(model, lr=0.1)
    scheduler = {"step": lambda: StepLR(adam, 2, 0.5),
                 "cosine": lambda: CosineAnnealingLR(adam, 6),
                 "plateau": lambda: ReduceLROnPlateau(adam, patience=0, threshold=10)}[kind]()
    trainer = Trainer(model, adam, MSELoss(), scheduler=scheduler)
    return trainer, DataLoader(data, 8, shuffle=True, seed=1)


@pytest.mark.parametrize("kind", ["step", "cosine", "plateau"])
def test_resume_keeps_the_schedule(tmp_path, kind):
    full, loader = make(kind)
    full.fit(loader, epochs=6)

    first, loader = make(kind)
    first.fit(loader, epochs=3, checkpoint_path=tmp_path / "c.npz")
    second, loader = make(kind)
    second.load(tmp_path / "c.npz", loader)
    second.fit(loader, epochs=3)

    assert [r["lr"] for r in second.history] == [r["lr"] for r in full.history[3:]]
    np.testing.assert_array_equal(second.model[0].weight.data, full.model[0].weight.data)