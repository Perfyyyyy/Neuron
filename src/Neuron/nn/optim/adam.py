import numpy as np

from .optimizer import Optimizer

class Adam(Optimizer):
    def __init__(self, parameters, lr = 0.001, betas = (0.9, 0.999), eps = 1e-8, weight_decay = 0.0):
        super().__init__(parameters)
        if not np.isfinite(lr) or lr <= 0:
            raise ValueError('lr must be positive and finite')
        if (len(betas) != 2 or not (0 <= betas[0] < 1 and 0 <= betas[1] < 1)):
            raise ValueError('betas must not contain [0, 1)')
        if not np.isfinite(eps) or eps <= 0:
            raise ValueError('eps must be positive and finite')
        if not np.isfinite(weight_decay) or weight_decay < 0:
            raise ValueError('weight_decay must be non-negative and finite')

        self.lr = float(lr)
        self.beta1 = float(betas[0])
        self.beta2 = float(betas[1])
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self._state = {}

    def step(self):
        for parameter in self.parameters:
            if parameter.grad is None or not parameter.needsGradient:
                continue

            gradient = parameter.grad.copy()

            if self.weight_decay:
                gradient = (gradient + self.weight_decay * parameter.data)

            key = id(parameter)

            if key not in self._state:
                self._state[key] = {'step': 0, 'first_moment': np.zeros_like(parameter.data), 'second_moment': np.zeros_like(parameter.data),}
            state = self._state[key]
            state['step'] += 1
            state['first_moment'] = (self.beta1 * state['first_moment'] + (1.0 - self.beta1) * gradient)
            state['second_moment'] = (self.beta2 * state['second_moment'] + (1.0 - self.beta2) * (gradient ** 2))
            step = state['step']
            first_hat = (state['first_moment'] / (1.0 - self.beta1 ** step))
            second_hat = (state['second_moment'] / (1.0 - self.beta2 ** step))
            update = (first_hat / (np.sqrt(second_hat) + self.eps))
            parameter.data = (parameter.data - self.lr * update)

        return self

    def stateDict(self):
        saved_states = []
        for parameter in self.parameters:
            state = self._state.get(id(parameter))
            if state is None:
                saved_states.append(None)
            else:
                saved_states.append({'step': state['step'], 'first_moment': (state['first_moment'].copy()), 'second_moment': (state['second_moment'].copy()),})
        return {'state': saved_states, 'lr': self.lr, 'betas': (self.beta1, self.beta2), 'eps': self.eps, 'weight_decay': self.weight_decay, }

    def loadStateDict(self, state):
        if not isinstance(state, dict):
            raise TypeError('Optimizer state must be a dictionary')
        saved_states = state.get('state')

        if (not isinstance(saved_states, (list, tuple)) or len(saved_states) != len(self.parameters)):
            raise ValueError('Optimizer state has an incompatible paramter count')

        prepared = {}

        for parameter, saved in zip(self.parameters, saved_states):
            if saved is None:
                continue

            first = np.asarray(saved['first_moment'], dtype = parameter.dtype)
            second = np.asarray(saved['second_moment'], dtype = parameter.dtype)

            if (first.shape != parameter.shape or second.shape != parameter.shape):
                raise ValueError('Adam moment shape doesn\'t match its parameter')

            step = saved['step']

            if (isinstance(step, bool) or not isinstance(step, (int, np.integer)) or step < 0):
                raise ValueError('Adam step must be a non-negative integer')

            prepared[id(parameter)] = {'step': int(step), 'first_moment': first.copy(), 'second_moment': second.copy(),}

        self._state = prepared
        for name in ('lr', 'eps', 'weight_decay'):
            if name in state:
                setattr(self, name, state[name])
        if 'betas' in state:
            self.beta1, self.beta2 = state['betas']
        return self