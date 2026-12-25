"""Train a small network on MNIST handwritten digits.

Run from the project root:  python examples/mnist.py
The data (about 11 MB) is downloaded to data/mnist the first time.
"""
import gzip
import time
import urllib.request
from pathlib import Path

import numpy as np

from Neuron.data import DataLoader, TensorDataset
from Neuron.nn import Sequential
from Neuron.nn.layers import Linear, ReLU
from Neuron.nn.losses import CrossEntropyLoss
from Neuron.nn.optim import Adam
from Neuron.training import Trainer, accuracy
from Neuron.utils import getLogger, spawnSeeds

URL = "https://raw.githubusercontent.com/fgnt/mnist/master/"
FOLDER = Path(__file__).resolve().parents[1] / "data" / "mnist"


def read(name):
    path = FOLDER / f"{name}.gz"
    if not path.exists():
        FOLDER.mkdir(parents=True, exist_ok=True)
        print(f"downloading {name}...")
        urllib.request.urlretrieve(URL + path.name, path)
    with gzip.open(path, "rb") as file:
        data = file.read()
    dims = data[3]
    shape = [int.from_bytes(data[4 + 4 * i:8 + 4 * i], "big") for i in range(dims)]
    return np.frombuffer(data, np.uint8, offset=4 + 4 * dims).reshape(shape)

def load(prefix):
    images = read(f"{prefix}-images-idx3-ubyte").reshape(-1, 784).astype(np.float32) / 255
    labels = read(f"{prefix}-labels-idx1-ubyte").astype(np.int64)
    return TensorDataset(images, labels)

def main():
    first, second, order = spawnSeeds(42, 3)
    train = DataLoader(load("train"), batch_size=64, shuffle=True, seed=order)
    test = DataLoader(load("t10k"), batch_size=256)

    model = Sequential(Linear(784, 128, rng=first), ReLU(), Linear(128, 10, rng=second))
    trainer = Trainer(model, Adam(model, lr=0.001), CrossEntropyLoss(),
                      metrics={"accuracy": accuracy}, logger=getLogger())

    start = time.perf_counter()
    trainer.fit(train, epochs=10)
    seconds = time.perf_counter() - start

    result = trainer.evaluate(test)
    print(f"test accuracy {result['accuracy']:.2%}  loss {result['loss']:.4f}  "
          f"training time {seconds:.0f}s")

if __name__ == "__main__":
    main()