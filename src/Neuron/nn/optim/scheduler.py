import math
import numpy as np

def _checkPositiveInt(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError(f'{name} must be a positive integer')
    return int(value)

class Scheduler:
    def __init__(self, optimizer):
        if not hasattr(optimizer, 'lr'):
            raise TypeError('optimizer must have a learning rate')

        self.optimizer = optimizer
        self.base_lr = optimizer.lr
        self.last_epoch = 0

    def getLr(self):
        raise NotImplementedError('scheduler.getLr() Not implemented')

    def step(self):
        self.last_epoch += 1
        self.optimizer.lr = self.getLr()
        return self

    def stateDict(self):
        return {name: value for name, value in vars(self).items() if name != 'optimizer'}

    def loadStateDict(self, state):
        if not isinstance(state, dict) or set(state) != set(self.stateDict()):
            raise ValueError('Scheduler state doesn\'t match this scheduler')

        for name, value in state.items():
            setattr(self, name, value)
        return self

class StepLR(Scheduler):
    def __init__(self, optimizer, step_size, gamma = 0.1):
        super().__init__(optimizer)
        if not np.isfinite(gamma) or gamma <= 0:
            raise ValueError('gamma must be positive and finite')

        self.step_size = _checkPositiveInt('step_size', step_size)
        self.gamma = float(gamma)

    def getLr(self):
        return self.base_lr * self.gamma ** (self.last_epoch // self.step_size)

class ExponentialLR(Scheduler):
    def __init__(self, optimizer, gamma):
        super().__init__(optimizer)
        if not np.isfinite(gamma) or gamma <= 0:
            raise ValueError('gamma must be positive and finite')
        self.gamma = float(gamma)

    def getLr(self):
        return self.base_lr * self.gamma ** self.last_epoch

class CosineAnnealingLR(Scheduler):
    def __init__(self, optimizer, t_max, eta_min = 0.0):
        super().__init__(optimizer)
        if not np.isfinite(eta_min) or not 0 <= eta_min <= self.base_lr:
            raise ValueError('eta_min must be between 0 and the starting lr')

        self.t_max = _checkPositiveInt('t_max', t_max)
        self.eta_min = float(eta_min)

    def getLr(self):
        progress = min(self.last_epoch, self.t_max) / self.t_max
        return self.eta_min + (self.base_lr - self.eta_min) * (1 + math.cos(math.pi * progress)) / 2

class ReduceLROnPlateau(Scheduler):
    def __init__(self, optimizer, factor = 0.1, patience = 10, threshold = 1e-4, min_lr = 0.0):
        super().__init__(optimizer)
        if not 0 < factor < 1:
            raise ValueError('factor must be 0 < factor < 1')

        if isinstance(patience, bool) or not isinstance(patience, (int, np.integer)) or patience < 0:
            raise ValueError('patience must be a non-negative integer')

        if threshold < 0 or min_lr < 0:
            raise ValueError('threshold and min_lr must be non-negative')

        self.factor = float(factor)
        self.patience = int(patience)
        self.threshold = float(threshold)
        self.min_lr = float(min_lr)
        self.best = math.inf
        self.bad_epochs = 0

    def step(self, metric):
        if not np.isfinite(metric):
            raise ValueError('metric must be finite')

        self.last_epoch += 1
        if metric < self.best - self.threshold:
            self.best = float(metric)
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1

        if self.bad_epochs > self.patience:
            self.optimizer.lr = max(self.optimizer.lr * self.factor, min(self.min_lr, self.optimizer.lr))
            self.bad_epochs = 0
        return self