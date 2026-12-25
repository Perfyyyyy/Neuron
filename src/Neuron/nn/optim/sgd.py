import numpy as np
from .optimizer import Optimizer

class SGD(Optimizer):
    def __init__(self, parameters, lr = 0.01, momentum = 0.0, dampening = 0.0, weight_decay = 0.0, nesterov = False):
        super().__init__(parameters)

        if not np.isfinite(lr) or lr <= 0:
            raise ValueError('lr must be positive and finite')

        if not np.isfinite(momentum) or not 0 <= momentum < 1:
            raise ValueError('Momentum should be 0 <= momentum < 1')

        if not np.isfinite(dampening) or not 0 <= dampening < 1:
            raise ValueError('Dampening should be 0 <= dampening < 1')

        if not np.isfinite(weight_decay) or weight_decay < 0:
            raise ValueError('Weight_decay should be non-negative and finite')

        if nesterov and momentum <= 0:
            raise ValueError('Nesterov momentum requires momentum > 0')

        if not isinstance(nesterov, (bool, np.bool_)):
            raise TypeError('nesterov expected boolean')

        self.lr = float(lr)
        self.momentum = float(momentum)
        self.dampening = float(dampening)
        self.weight_decay = float(weight_decay)
        self.nesterov = bool(nesterov)
        self._velocity = {}

    def step(self):
        for parameter in self.parameters:
            if parameter.grad is None or not parameter.needsGradient:
                continue
            gradient = parameter.grad.copy()

            if self.weight_decay:
                gradient = (gradient + self.weight_decay * parameter.data)

            if self.momentum:
                key = id(parameter)
                if key not in self._velocity:
                    velocity = gradient.copy()
                else:
                    velocity = (self.momentum * self._velocity[key] + (1.0 - self.dampening) * gradient)
                self._velocity[key] = velocity.copy()

                gradient = (gradient + self.momentum * velocity if self.nesterov else velocity)
            parameter.data = (parameter.data - self.lr * gradient)
        return self

    def stateDict(self):
        return {'velocity':[self._velocity[id(parameter)].copy() if id(parameter) in self._velocity else None for parameter in self.parameters],
                'lr': self.lr, 'momentum': self.momentum, 'dampening': self.dampening, 'weight_decay': self.weight_decay, 'nesterov': self.nesterov}

    def loadStateDict(self, state):
        if not isinstance(state, dict):
            raise TypeError('Optimizer state must be dictionary')

        velocity = state.get('velocity')

        if (not isinstance(velocity, (list, tuple)) or len(velocity) != len(self.parameters)):
            raise ValueError('Optimizer state has an incompatible parameter count')

        prepared = {}

        for parameter, value in zip(self.parameters, velocity):
            if value is None:
                continue

            array = np.asarray(value, dtype = parameter.dtype)

            if array.shape != parameter.shape:
                raise ValueError('Momentum buffer shape doesn\'t match its parameter')

            prepared[id(parameter)] = array.copy()
        self._velocity = prepared
        for name in ('lr', 'momentum', 'dampening', 'weight_decay', 'nesterov'):
            if name in state:
                setattr(self, name, state[name])
        return self