import numpy as np
import pytest
from Neuron.core import Tensor
from Neuron.data import (Compose, DataLoader, Dataset, Flatten, Normalize,
                         RandomHorizontalFlip, TensorDataset, ToFloat, randomSplit)
from Neuron.nn.losses import CrossEntropyLoss
from Neuron.nn import Sequential
from Neuron.nn.layers import Linear, ReLU
from Neuron.nn.optim import Adam


def pairs(n=10):
    return TensorDataset(np.arange(n), np.arange(n) * 10)


def seen(loader):
    return [int(v) for x, _ in loader for v in x.data]


@pytest.mark.parametrize("size,batch,drop,count", [
    (10, 3, False, 4), (10, 3, True, 3), (9, 3, False, 3), (2, 5, False, 1),
    (2, 5, True, 0), (0, 4, False, 0)])
def test_batch_count(size, batch, drop, count):
    loader = DataLoader(pairs(size), batch, drop_last=drop)
    assert len(loader) == count == len(list(loader))


def test_shuffle_keeps_pairs_and_changes_each_epoch():
    loader = DataLoader(pairs(50), 8, shuffle=True, seed=0)
    for x, y in loader:
        np.testing.assert_array_equal(y.data, x.data * 10)
    first, second = seen(loader), seen(loader)
    assert first != second and sorted(first) == sorted(second) == list(range(50))


def test_seed_repeats_the_run():
    a = DataLoader(pairs(), 4, shuffle=True, seed=3)
    b = DataLoader(pairs(), 4, shuffle=True, seed=3)
    assert [seen(a), seen(a)] == [seen(b), seen(b)]


def test_no_shuffle_and_types():
    x, y = next(iter(DataLoader(TensorDataset(Tensor(np.ones((4, 2), np.float32)), [0, 1, 0, 1]), 3)))
    assert isinstance(x, Tensor) and x.shape == (3, 2) and x.dtype == np.float32
    assert np.issubdtype(y.dtype, np.integer) and y.tolist() == [0, 1, 0]
    assert seen(DataLoader(pairs(), 4)) == list(range(10))


def test_custom_dataset_returning_dicts():
    class Squares(Dataset):
        def __len__(self):
            return 4

        def __getitem__(self, i):
            return {"x": i, "y": i * i}

    batch = next(iter(DataLoader(Squares(), 4)))
    assert batch["y"].tolist() == [0, 1, 4, 9]


def test_split():
    train, test = randomSplit(pairs(), [8, 2], seed=0)
    values = [int(x) for part in (train, test) for x, _ in part]
    assert len(train) == 8 and len(test) == 2 and sorted(values) == list(range(10))
    with pytest.raises(ValueError):
        randomSplit(pairs(), [5, 2])


@pytest.mark.parametrize("make", [
    lambda: TensorDataset(), lambda: TensorDataset(np.ones(2), np.ones(3)),
    lambda: TensorDataset(5), lambda: DataLoader(pairs(), 0), lambda: DataLoader(pairs(), 1.5)])
def test_bad_arguments(make):
    with pytest.raises(ValueError):
        make()


def test_index_errors():
    with pytest.raises(IndexError):
        pairs()[10]
    assert pairs()[-1][0] == 9


def test_transforms():
    image = np.array([[0, 255], [255, 0]], np.uint8)
    out = Compose([ToFloat(255), Normalize(0.5, 0.5), Flatten()])(image)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, [-1, 1, 1, -1])
    np.testing.assert_array_equal(RandomHorizontalFlip(1)(image), image[:, ::-1])
    np.testing.assert_array_equal(RandomHorizontalFlip(0)(image), image)


def test_transforms_leave_stored_data_alone():
    def clear(x):
        x[:] = 0
        return x

    data = TensorDataset(np.ones((2, 3)), transform=clear)
    data[0]
    assert data.arrays[0].sum() == 6


def test_training_with_batches():
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, (400, 2)).astype(np.float32)
    y = (x[:, 0] * x[:, 1] > 0).astype(np.int64)
    train, test = randomSplit(TensorDataset(x, y), [320, 80], seed=0)
    model = Sequential(Linear(2, 32, rng=0), ReLU(), Linear(32, 2, rng=1))
    optimizer, criterion = Adam(model, lr=0.01), CrossEntropyLoss()

    for _ in range(30):
        for inputs, targets in DataLoader(train, 32, shuffle=True, seed=0):
            optimizer.zeroGrad()
            criterion(model(inputs), targets).backwardPropagation()
            optimizer.step()

    inputs, targets = next(iter(DataLoader(test, len(test))))
    assert (model(inputs).data.argmax(1) == targets.data).mean() > 0.9