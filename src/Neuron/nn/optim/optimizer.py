import numpy as np
from ..parameter import Parameter

class Optimizer:
    def __init__(self, parameters):
        if (hasattr(parameters, 'parameters') and callable(parameters.parameters)):
            parameters = parameters.parameters()
        elif isinstance(parameters, Parameter):
            parameters = [parameters]
        params = []
        seen = set()

        for parameter in parameters:
            if not isinstance(parameter, Parameter):
                raise TypeError('Expected parameter instance')

            if id(parameter) not in seen:
                params.append(parameter)
                seen.add(id(parameter))

        self.parameters = params

    def zeroGrad(self, set_to_none = True):
        if not isinstance(set_to_none, (bool, np.bool_)):
            raise TypeError('Expected boolean')

        for parameter in self.parameters:
            if set_to_none:
                parameter.zero_grad()
            elif parameter.grad is not None:
                parameter.grad = np.zeros_like(parameter.data)

        return self

    def step(self):
        raise NotImplementedError('optimizer.step() Not implemented')

    def stateDict(self):
        raise NotImplementedError('optimizer.stateDict() Not implemented')

    def loadStateDict(self, state):
        raise NotImplementedError('optimizer.loadStateDict() not implemented')