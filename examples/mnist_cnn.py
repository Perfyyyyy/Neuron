import time
from pathlib import Path
from mnist import load
from Neuron.data import DataLoader, TensorDataset
from Neuron.nn import Sequential
from Neuron.nn.layers import Conv2d, Dropout, Flatten, Linear, MaxPool2d, ReLU
from Neuron.nn.losses import CrossEntropyLoss
from Neuron.nn.optim import Adam
from Neuron.serialization import saveModel
from Neuron.training import Trainer, accuracy
from Neuron.utils import getLogger, spawnSeeds
from Neuron.nn.layers import BatchNorm2d
from Neuron.nn.optim import CosineAnnealingLR

ROOT = Path(__file__).resolve().parents[1]
EPOCHS = 5

def images(prefix):
    flat, labels = load(prefix).arrays
    return TensorDataset(flat.reshape(-1, 1, 28, 28), labels)

def buildModel(seeds):
    return Sequential(
        Conv2d(1, 16, 3, padding=1, rng=seeds[0]), BatchNorm2d(16), ReLU(), MaxPool2d(2),
        Conv2d(16, 32, 3, padding=1, rng=seeds[1]), BatchNorm2d(32), ReLU(), MaxPool2d(2),
        Flatten(),
        Linear(32 * 7 * 7, 128, rng=seeds[2]), ReLU(), Dropout(0.3, seed=seeds[3]),
        Linear(128, 10, rng=seeds[4]),
    )

def main():
    seeds = spawnSeeds(42, 6)
    train = DataLoader(images("train"), batch_size=64, shuffle=True, seed=seeds[5])
    test = DataLoader(images("t10k"), batch_size=256)
    model = buildModel(seeds)
    logger = getLogger()
    optimizer = Adam(model, lr=0.001)
    trainer = Trainer(model, optimizer, CrossEntropyLoss(), metrics={"accuracy": accuracy},
                  logger=logger, scheduler=CosineAnnealingLR(optimizer, t_max=EPOCHS))

    start = time.perf_counter()
    trainer.fit(train, epochs=EPOCHS)
    result = trainer.evaluate(test)
    logger.info(f"test accuracy {result['accuracy']:.2%}  loss {result['loss']:.4f}  "
                f"training time {time.perf_counter() - start:.0f}s")
    saveModel(model, ROOT / "checkpoints" / "mnist_cnn.npz")

if __name__ == "__main__":
    main()