<div align="center">

# Neuron

**A deep learning library built from scratch on NumPy, with its own autograd engine.**

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/built%20on-NumPy-013243?logo=numpy&logoColor=white)
![MNIST](https://img.shields.io/badge/MNIST%20test%20accuracy-99.05%25-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)

[Features](#-features) · [Install](#-installation) · [Quick start](#-quick-start) · [MNIST](#-mnist) · [Roadmap](#%EF%B8%8F-roadmap)

</div>

---

Neuron shows how a deep learning framework works on the inside, from the gradient of a single multiplication up to a full training loop. The only runtime dependency is NumPy.

## Features

| Area | What you get |
|---|---|
| **Autograd** | Reverse-mode differentiation, broadcasting, detection of unsafe in-place changes |
| **Operations** | Arithmetic, reductions, `matmul`, `einsum`, linear algebra, shape ops, indexing |
| **Modules** | `Module`, `Parameter`, `Sequential`, `ModuleList` |
| **Layers** | `Linear`, `Conv2d`, `MaxPool2d`, `AvgPool2d`, `Flatten`, `Dropout`, `ReLU`, `Sigmoid`, `Tanh`, `Softmax`, `Identity` |
| **Initialization** | Xavier and Kaiming, uniform and normal |
| **Losses** | MSE, L1 and cross-entropy |
| **Optimizers** | SGD (momentum, Nesterov) and Adam |
| **Data** | `Dataset`, `DataLoader`, random splits, transforms |
| **Training** | `Trainer` with metrics, early stopping and checkpoints |
| **Serialization** | Save and load models without pickle |

## Installation

```bash
git clone https://github.com/USERNAME/Neuron.git
cd Neuron
python -m venv .venv
```

Activate the environment (`.venv\Scripts\activate` on Windows, `source .venv/bin/activate` on macOS or Linux), then:

```bash
python -m pip install -e ".[dev]"
```

## Quick start

Learn XOR, the classic problem a single linear layer can’t solve:

```python
import numpy as np

from Neuron.nn import Sequential
from Neuron.nn.layers import Linear, Tanh
from Neuron.nn.losses import MSELoss
from Neuron.nn.optim import Adam

x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
y = np.array([[0], [1], [1], [0]], dtype=np.float32)

model = Sequential(Linear(2, 8, rng=0), Tanh(), Linear(8, 1, rng=1))
optimizer = Adam(model, lr=0.05)
criterion = MSELoss()

for step in range(500):
    optimizer.zeroGrad()
    loss = criterion(model(x), y)
    loss.backwardPropagation()
    optimizer.step()

print(model(x).numpy().round(2))
```

## Autograd on its own

```python
from Neuron.core import Tensor

x = Tensor([1.0, 2.0, 3.0], needsGradient=True)
y = (x ** 2).sum()
y.backwardPropagation()

print(x.grad)  # [2. 4. 6.]
```

## MNIST

[MNIST](examples/mnist.py) is a set of 70,000 images of handwritten digits, and a standard first test for a neural network library.

```bash
python examples/mnist.py        # fully connected, under a minute
python examples/mnist_cnn.py    # convolutional, a few minutes
```

| Model | Parameters | Epochs | Test accuracy |
|---|---|---|---|
| `Linear(784, 128)` → `ReLU` → `Linear(128, 10)` | 101,770 | 10 | 97.76% |
| Two `Conv2d` + `MaxPool2d` blocks, then two `Linear` layers | 206,922 | 5 | **99.05%** |

Both use Adam (learning rate 0.001), batch size 64 and seed 42. The CNN lowers the rate to 0.0002 for its last two epochs.

## Saving and resuming

```python
from Neuron.serialization import saveCheckpoint, loadCheckpoint

saveCheckpoint("checkpoint.npz", model, optimizer, epoch=5)
extra = loadCheckpoint("checkpoint.npz", model, optimizer)
```

## Things to know

| Behaviour | What to do |
|---|---|
| `tensor.data` is read-only | Assign a new array: `p.data = new_values` |
| `np.asarray` raises on tensors that need gradients | Call `.numpy()` to get a copy |
| Gradients accumulate | Call `optimizer.zeroGrad()` before each backward pass |

## Project structure

```text
Neuron/
├── src/Neuron/
│   ├── core/              # Tensor, operations, shapes
│   ├── nn/
│   │   ├── initialization/
│   │   ├── layers/
│   │   ├── losses/
│   │   └── optim/
│   ├── data/
│   ├── serialization/
│   ├── training/
│   └── utils/
├── examples/
├── experiments/
├── benchmarks/
├── docs/
└── tests/
```

## Testing

```bash
python -m pytest tests -q
```

Gradients are checked against finite differences.

## Roadmap

- [x] Autograd engine
- [x] Modules, layers, losses and optimizers
- [x] Data loading, training and serialization
- [x] MNIST example
- [x] Convolution and pooling
- [ ] Batch normalization
- [ ] Learning rate schedulers
- [ ] `no_grad` mode

## Contributing

Issues and pull requests are welcome. Please include a test with any new operation or bug fix.

## 🙏 Acknowledgements

The API design is inspired by [PyTorch](https://pytorch.org/).

## 📄 License

Released under the [MIT License](LICENSE).