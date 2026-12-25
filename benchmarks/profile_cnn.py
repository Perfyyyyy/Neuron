import cProfile
import pstats
import numpy as np
from ..examples.mnist_cnn import buildModel
from Neuron.data import DataLoader, TensorDataset
from Neuron.nn.losses import CrossEntropyLoss
from Neuron.nn.optim import Adam

def main():
    rng = np.random.default_rng(0)
    data = TensorDataset(rng.random((1280, 1, 28, 28), np.float32), rng.integers(0, 10, 1280))
    model = buildModel(range(5))
    optimizer, criterion = Adam(model), CrossEntropyLoss()
    profiler = cProfile.Profile()
    profiler.enable()
    for inputs, targets in DataLoader(data, 64):
        optimizer.zeroGrad()
        criterion(model(inputs), targets).backwardPropagation()
        optimizer.step()
    profiler.disable()
    pstats.Stats(profiler).strip_dirs().sort_stats("tottime").print_stats(8)

if __name__ == "__main__":
    main()