from collections import OrderedDict
from collections.abc import Mapping

import numpy as np

from ..core.tensor import Tensor
from .parameter import Parameter

class Module:
    def __init__(self):
        object.__setattr__(self, '_parameters', OrderedDict())
        object.__setattr__(self, '_modules', OrderedDict())
        object.__setattr__(self, 'training', True)

    def __setattr__(self, name, value):
        parameters = self.__dict__.get('_parameters')
        modules = self.__dict__.get('_modules')

        if parameters is None or modules is None:
            if isinstance(value, (Parameter, Module)):
                raise AttributeError('Call super().__init__() before assigning layers or parameters')
            object.__setattr__(self, name, value)
            return

        object.__setattr__(self, name, value)

        if name.startswith('_'):
            return
        
        if isinstance(value, Parameter):
            modules.pop(name, None)
            parameters[name] = value
        elif isinstance(value, Module):
            parameters.pop(name, None)
            modules[name] = value
        else:
            parameters.pop(name, None)
            modules.pop(name, None)

    def __delattr__(self, name):
        object.__delattr__(self, name)
        self.__dict__.get('_parameters', {}).pop(name, None)
        self.__dict__.get('_modules', {}).pop(name, None)

    def forward(self, *args, **kwargs):
        raise NotImplementedError(f'{self.__class__.__name__}.forward() must be implemented')

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    @staticmethod
    def _checkName(name):
        if not isinstance(name, str) or not name:
            raise ValueError('Module and parameter names mustn\'t be empty')

        if '.' in name:
            raise ValueError('Module and paramter names mustn\'t contain dots')

        if name.startswith('_'):
            raise ValueError('Names starting with _ are reserved internally')

    def registerParameter(self, name, parameter):
        self._checkName(name)

        if parameter is not None and not isinstance(parameter, Parameter):
            raise TypeError('Parameter must be a parameter or None')

        if hasattr(self, name) and name not in self._parameters:
            raise KeyError(f'Attribute {name} already exists')

        setattr(self, name, parameter)

        if parameter is None:
            self._parameters[name] = None
        return self

    def addModule(self, name, module):
        self._checkName(name)

        if not isinstance(module, Module):
            raise TypeError('Module must be an instance of Module')

        if hasattr(self, name) and name not in self._modules:
            raise KeyError(f'Attribute {name} already exists')

        setattr(self, name, module)
        return self

    def namedParameters(self, prefix = '', recurse = True, remove_duplicate = True):
        seen_parameters = set()
        active_modules = set()

        def walk(module, current_prefix):
            if id(module) in active_modules:
                raise RuntimeError('A cycle was detected in module tree')
            active_modules.add(id(module))

            for name, parameter in module._parameters.items():
                if parameter is None:
                    continue
                if remove_duplicate and id(parameter) in seen_parameters:
                    continue
                seen_parameters.add(id(parameter))
                yield (f'{current_prefix}.{name}' if current_prefix else name), parameter

            if recurse:
                for name, child in module._modules.items():
                    child_prefix = f'{current_prefix}.{name}' if current_prefix else name
                    yield from walk(child, child_prefix)

            active_modules.remove(id(module))

        yield from walk(self, prefix)

    def parameters(self, recurse = True):
        for _, parameter in self.namedParameters(recurse = recurse):
            yield parameter

    def namedChildren(self):
        yield from self._modules.items()

    def children(self):
        for _, child in self.namedChildren():
            yield child

    def namedModules(self, memo = None, prefix = ''):
        if memo is None:
            memo = set()

        if id(self) in memo:
            return

        memo.add(id(self))

        yield prefix, self

        for name, child in self._modules.items():
            child_prefix = (f'{prefix}.{name}' if prefix else name)
            yield from child.namedModules(memo = memo, prefix = child_prefix)

    def modules(self):
        for _, module in self.namedModules():
            yield module

    def train(self, mode = True):
        if not isinstance(mode, (bool, np.bool_)):
            raise TypeError('Mode must be a boolean')

        mode = bool(mode)
        for module in self.modules():
            object.__setattr__(module, 'training', mode)
        return self

    def eval(self):
        return self.train(False)

    def zeroGrad(self, set_to_none = True):
        if not isinstance(set_to_none, (bool, np.bool_)):
            raise TypeError('set_to_none must be boolean')

        for parameter in self.parameters():
            if set_to_none or parameter.grad is None:
                parameter.zero_grad()
            elif parameter.needsGradient:
                parameter.grad = np.zeros_like(parameter.data)
        return self

    def apply(self, fn):
        if not callable(fn):
            raise TypeError('The function must be callable')

        for child in self.children():
            child.apply(fn)

        fn(self)
        return self

    def stateDict(self):
        state = OrderedDict()

        for name, parameter in self.namedParameters(remove_duplicate = False):
            state[name] = parameter.numpy()
        return state

    def loadStateDict(self, state_dict, strict = True):
        if not isinstance(state_dict, Mapping):
            raise TypeError('State dict must be a mapping')

        if not isinstance(strict, (bool, np.bool_)):
            raise TypeError('Strict must be boolean')

        current = OrderedDict(self.namedParameters(remove_duplicate = False))
        missing = [name for name in current if name not in state_dict]
        unexpected = [name for name in state_dict if name not in current]

        if strict and (missing or unexpected):
            raise KeyError(f'state_dict mismatch; missing keys: {missing}; unexpected keys: {unexpected}')

        prepared = []
        for name, parameter in current.items():
            if name not in state_dict:
                continue
            value = state_dict[name]
            if isinstance(value, Tensor):
                value = value.numpy()
            array = np.asarray(value)

            if array.shape != parameter.shape:
                raise ValueError(f'Shape mismatch for {name}, expected {parameter.shape} but received {array.shape}')
            if not np.issubdtype(array.dtype, np.number):
                raise TypeError(f'State for {name} must have numerical values')

            prepared.append((parameter, array.astype(parameter.dtype, copy = True)))

        for parameter, array in prepared:
            parameter.data = array
            parameter.zero_grad()

        return missing, unexpected

    def extraRepresentation(self):
        return ''

    def __repr__(self):
        extra = self.extraRepresentation()
        header = self.__class__.__name__

        if extra:
            header += f'({extra})'

        if not self._modules:
            return header if extra else header + '()'

        lines = [header + '(']
        for name, module in self._modules.items():
            rendered = repr(module).replace('\n', '\n  ')
            lines.append(f'  ({name}): {rendered}')
        lines.append(')')
        return '\n'.join(lines)