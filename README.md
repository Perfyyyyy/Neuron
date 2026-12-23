<div align="center">

# 🧠 Neuron

**A small deep learning library with its own autograd engine, built from scratch on NumPy.**

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/built%20on-NumPy-013243?logo=numpy&logoColor=white)
![Status](https://img.shields.io/badge/status-work%20in%20progress-orange)
![License](https://img.shields.io/badge/license-MIT-green)

</div>

---

## ✨ Features

- **Reverse-mode autograd** with an iterative graph traversal, so deep graphs don’t hit Python’s recursion limit
- **NumPy-style broadcasting** with gradients summed back to the right shapes
- **Wide op coverage:** arithmetic, reductions, linear algebra (`matmul`, `einsum`, `inverse`, `determinant`), shape ops, indexing and math functions
- **Safety checks:** in-place changes that would corrupt gradients are detected, and silent NumPy conversion of tracked tensors is blocked
- **Tested** against numerical gradients with `pytest`

## 🚀 Getting started

```bash
git clone https://github.com/Perfyyyyy/Neuron.git
cd Neuron
python -m venv .venv
```

Activate the environment (`.venv\Scripts\activate` on Windows, `source .venv/bin/activate` on macOS or Linux), then:

```bash
python -m pip install numpy pytest
python -m pip install -e .
```

## ⚡ Quick example

```python
from Neuron.core import Tensor, operations as ops

# Learn logical OR (the last column of x acts as a bias)
x = Tensor([[0.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0]])
target = Tensor([[-1.0], [1.0], [1.0], [1.0]])
w = Tensor([[0.0], [0.0], [0.0]], needsGradient=True)

for step in range(500):
    prediction = ops.tanh(x @ w)
    loss = ops.mean(ops.square(prediction - target))

    w.zero_grad()
    loss.backwardPropagation()
    w.data = w.data - 0.5 * w.grad

print(f"final loss: {loss.item():.4f}")
```

## 📖 Things to know

| Behaviour | What to do |
|---|---|
| `tensor.data` is read-only | Assign a new array: `w.data = w.data - step` |
| `np.asarray` raises on tensors that need gradients | Call `.numpy()` to get a copy |
| Gradients accumulate across backward calls | Call `.zero_grad()` before each one |

## 🗺️ Roadmap

- [x] Tensor and autograd core
- [ ] `nn`: modules, parameters and `Sequential`
- [ ] Layers: linear, convolution, dropout, flatten
- [ ] Activations: ReLU, sigmoid, tanh, softmax
- [ ] Losses and optimizers
- [ ] Data loading, training loops and serialization

## 🗂️ Project structure

```text
Neuron/
├── src/Neuron/
│   ├── core/            # Tensor, operations, shape utilities
│   ├── nn/              # layers and activations
│   ├── losses/
│   ├── optim/
│   ├── data/
│   ├── training/
│   ├── serialization/
│   └── utils/
├── tests/
├── pyproject.toml
└── pytest.ini
```

## 🧪 Running tests

```bash
python -m pytest tests -q
```

## 🤝 Contributing

Issues and pull requests are welcome. Please add a test for any new op or bug fix.

## 📄 License

Released under the [MIT License](LICENSE).