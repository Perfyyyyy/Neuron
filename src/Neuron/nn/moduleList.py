from .module import Module

class ModuleList(Module):
    def __init__(self, modules = None):
        super().__init__()
        if modules is not None:
            self.extend(modules)

    def __len__(self):
        return len(self._modules)

    def __iter__(self):
        return iter(self._modules.values())

    def __getitem__(self, index):
        values = list(self._modules.values())

        if isinstance(index, slice):
            return ModuleList(values[index])

        return values[index]

    def __setitem__(self, index, module):
        if not isinstance(module, Module):
            raise TypeError('ModuleList elements must be Modules')

        setattr(self, list(self._modules)[index], module)

    def __delitem__(self, index):
        values = list(self._modules.values())
        del values[index]
        self._replaceAll(values)

    def _replaceAll(self, modules):
        for name in list(self._modules):
            delattr(self, name)
        self.extend(modules)

    def append(self, module):
        self.addModule(str(len(self._modules)), module)
        return self

    def extend(self, modules):
        for module in modules:
            self.append(module)
        return self

    def insert(self, index, module):
        if not isinstance(module, Module):
            raise TypeError('ModuleList elements must be Modules')

        values = list(self._modules.values())
        values.insert(index, module)
        self._replaceAll(values)
        return self

    def extraRepresentation(self):
        return f'{len(self)} modules'