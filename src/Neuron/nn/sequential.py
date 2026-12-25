from collections.abc import Mapping
from .module import Module

class Sequential(Module):
    def __init__(self, *modules):
        super().__init__()

        if len(modules) == 1 and isinstance(modules[0], Mapping):
            for name, module in modules[0].items():
                self.addModule(name, module)
            return

        if len(modules) == 1 and isinstance(modules[0], (list, tuple)):
            modules = tuple(modules[0])

        for module in modules:
            self.append(module)

    def forward(self, x):
        for module in self._modules.values():
            x = module(x)
        return x

    def __len__(self):
        return len(self._modules)

    def __iter__(self):
        return iter(self._modules.values())

    def __getitem__(self, index):
        values = list(self._modules.values())

        if isinstance(index, slice):
            return Sequential(*values[index])

        if isinstance(index, str):
            return self._modules[index]
        return values[index]

    def append(self, module):
        index = len(self._modules)
        while str(index) in self._modules:
            index += 1
        self.addModule(str(index), module)
        return self

    def extend(self, modules):
        for module in modules:
            self.append(module)
        return self