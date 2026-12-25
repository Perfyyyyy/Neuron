import numpy as np
import pytest

from Neuron.core import Tensor
from Neuron.core.gradMode import noGrad
from Neuron.data import DataLoader, TensorDataset
from Neuron.nn import (
    Adam, BatchNorm1d, BatchNorm2d, Conv2d, CosineAnnealingLR, CrossEntropyLoss,
    Dropout, Flatten, Linear, MaxPool2d, ReLU, Sequential, Tanh,
)
from Neuron.training import Trainer, accuracy
from Neuron.utils import seedEverything


def makeImages(samples=64, seed=17):
    rng = np.random.default_rng(seed)
    images = rng.normal(size=(samples, 1, 8, 8)).astype(np.float32)
    labels = (images[:, :, :4, :].mean(axis=(1, 2, 3)) > 0).astype(np.int64)
    return TensorDataset(images, labels)


def buildCnn():
    return Sequential(
        Conv2d(1, 4, 3, padding=1, rng=11),
        BatchNorm2d(4),
        ReLU(),
        MaxPool2d(2),
        Flatten(),
        Linear(4 * 4 * 4, 12, rng=12),
        ReLU(),
        Linear(12, 2, rng=13),
    )


def makeCnnTrainer(model, epochs=3):
    optimizer = Adam(model, lr=1e-3)
    scheduler = CosineAnnealingLR(optimizer, t_max=epochs)
    trainer = Trainer(
        model, optimizer, CrossEntropyLoss(), metrics={'accuracy': accuracy},
        scheduler=scheduler,
    )
    return trainer


def makeResumeData():
    rng = np.random.default_rng(123)
    x = rng.normal(size=(48, 5)).astype(np.float32)
    y = ((x[:, 0] - 0.5 * x[:, 1] + x[:, 2]) > 0).astype(np.int64)
    dataset = TensorDataset(x, y)
    return DataLoader(dataset, batch_size=8, shuffle=True, seed=31), DataLoader(dataset, batch_size=16)


def buildResumeModel():
    return Sequential(
        Linear(5, 10, rng=21),
        BatchNorm1d(10),
        Tanh(),
        Dropout(0.25, seed=22),
        Linear(10, 2, rng=23),
    )


def makeResumeTrainer(model, epochs=4):
    optimizer = Adam(model, lr=0.01)
    scheduler = CosineAnnealingLR(optimizer, t_max=epochs)
    return Trainer(model, optimizer, CrossEntropyLoss(), scheduler=scheduler)


def assertModelStatesEqual(left, right):
    left_state, right_state = left.stateDict(), right.stateDict()
    assert list(left_state) == list(right_state)
    for name in left_state:
        np.testing.assert_array_equal(left_state[name], right_state[name])


def assertAdamStatesEqual(left, right):
    a, b = left.stateDict(), right.stateDict()
    assert a['lr'] == b['lr']
    assert a['betas'] == b['betas']
    assert a['eps'] == b['eps']
    assert a['weight_decay'] == b['weight_decay']
    assert len(a['state']) == len(b['state'])
    for first, second in zip(a['state'], b['state']):
        assert (first is None) == (second is None)
        if first is not None:
            assert first['step'] == second['step']
            np.testing.assert_array_equal(first['first_moment'], second['first_moment'])
            np.testing.assert_array_equal(first['second_moment'], second['second_moment'])


def test_cnn_training_pipeline_runs_end_to_end():
    dataset = makeImages()
    train_loader = DataLoader(dataset, batch_size=8, shuffle=True, seed=7)
    valid_loader = DataLoader(dataset, batch_size=16)
    model = buildCnn()
    trainer = makeCnnTrainer(model)

    history = trainer.fit(train_loader, valid_loader, epochs=3)

    assert len(history) == 3
    assert trainer.epoch == 3
    for record in history:
        assert np.isfinite(record['train_loss'])
        assert np.isfinite(record['valid_loss'])
        assert np.isfinite(record['valid_accuracy'])
    result = trainer.evaluate(valid_loader)
    assert np.isfinite(result['loss'])
    assert 0.0 <= result['accuracy'] <= 1.0


def test_evaluation_does_not_change_batchnorm_or_gradients():
    model = buildCnn()
    loader = DataLoader(makeImages(samples=24), batch_size=8)
    model.train()
    for inputs, _ in loader:
        model(inputs)

    # Seed existing gradients to ensure evaluation leaves them untouched.
    for parameter in model.parameters():
        parameter.grad = np.ones_like(parameter.data)

    before_buffers = {name: value.numpy() for name, value in model.namedBuffers()}
    before_grads = [parameter.grad.copy() for parameter in model.parameters()]
    modes = [module.training for module in model.modules()]

    model[1].eval()
    modes = [module.training for module in model.modules()]
    result = Trainer(model, Adam(model), CrossEntropyLoss()).evaluate(loader)

    after_buffers = dict(model.namedBuffers())
    for name, before in before_buffers.items():
        np.testing.assert_array_equal(after_buffers[name].data, before)
    for parameter, before in zip(model.parameters(), before_grads):
        np.testing.assert_array_equal(parameter.grad, before)
    assert [module.training for module in model.modules()] == modes
    assert np.isfinite(result['loss'])

    inputs, _ = next(iter(loader))
    with noGrad():
        output = model(inputs)
    assert not output.needsGradient


def test_checkpoint_restores_model_buffers_optimizer_scheduler_and_history(tmp_path):
    train_loader, valid_loader = makeResumeData()
    model = buildResumeModel()
    trainer = makeResumeTrainer(model)
    trainer.fit(train_loader, valid_loader, epochs=2)
    path = tmp_path / 'integration_checkpoint.npz'
    trainer.save(path, train_loader)

    restored_model = buildResumeModel()
    restored_trainer = makeResumeTrainer(restored_model)
    restored_loader, _ = makeResumeData()
    restored_trainer.load(path, restored_loader)

    assertModelStatesEqual(model, restored_model)
    assertAdamStatesEqual(trainer.optimizer, restored_trainer.optimizer)
    assert trainer.scheduler.stateDict() == restored_trainer.scheduler.stateDict()
    assert trainer.epoch == restored_trainer.epoch
    assert trainer.best_loss == restored_trainer.best_loss
    assert trainer.waited == restored_trainer.waited
    assert trainer.history == restored_trainer.history


def test_resumed_training_matches_uninterrupted_training(tmp_path):
    full_train, full_valid = makeResumeData()
    full_model = buildResumeModel()
    full_trainer = makeResumeTrainer(full_model)
    full_trainer.fit(full_train, full_valid, epochs=4)

    split_train, split_valid = makeResumeData()
    split_model = buildResumeModel()
    split_trainer = makeResumeTrainer(split_model)
    split_trainer.fit(split_train, split_valid, epochs=2)
    checkpoint = tmp_path / 'resume.npz'
    split_trainer.save(checkpoint, split_train)

    resumed_model = buildResumeModel()
    resumed_trainer = makeResumeTrainer(resumed_model)
    resumed_train, resumed_valid = makeResumeData()
    resumed_trainer.load(checkpoint, resumed_train)
    resumed_trainer.fit(resumed_train, resumed_valid, epochs=2)

    assertModelStatesEqual(full_model, resumed_model)
    assertAdamStatesEqual(full_trainer.optimizer, resumed_trainer.optimizer)
    assert full_trainer.scheduler.stateDict() == resumed_trainer.scheduler.stateDict()
    assert full_trainer.epoch == resumed_trainer.epoch == 4
    assert full_trainer.history == resumed_trainer.history


def test_fixed_seeds_make_training_reproducible():
    def run():
        seedEverything(2026)
        train_loader, valid_loader = makeResumeData()
        model = buildResumeModel()
        trainer = makeResumeTrainer(model)
        trainer.fit(train_loader, valid_loader, epochs=3)
        return model, trainer

    first_model, first_trainer = run()
    second_model, second_trainer = run()

    assertModelStatesEqual(first_model, second_model)
    assert first_trainer.history == second_trainer.history
    assertAdamStatesEqual(first_trainer.optimizer, second_trainer.optimizer)


def test_checkpoint_preserves_early_stopping_wait_counter(tmp_path):
    train_loader, valid_loader = makeResumeData()
    model = buildResumeModel()
    trainer = makeResumeTrainer(model)
    trainer.waited = 2
    trainer.history = [{'epoch': 1, 'train_loss': 0.5, 'valid_loss': 0.6}]
    path = tmp_path / 'early_stopping.npz'
    trainer.save(path, train_loader)

    restored = makeResumeTrainer(buildResumeModel())
    restored.load(path, makeResumeData()[0])
    assert restored.waited == 2
    assert restored.history == trainer.history
