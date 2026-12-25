from collections.abc import Mapping
import numpy as np
from ..core.tensor import Tensor

def defaultCollate(samples):
    first = samples[0]

    if isinstance(first, Mapping):
        if any(not isinstance(s, Mapping) or s.keys() != first.keys() for s in samples):
            raise ValueError('All samples must have the same keys')
        return {key: defaultCollate([s[key] for s in samples]) for key in first}
    if isinstance(first, (tuple, list)):
        if any(not isinstance(s, (tuple, list)) or len(s) != len(first) for s in samples):
            raise ValueError('All samples must have the same number of items')
        return tuple(defaultCollate(list(items)) for items in zip(*samples))

    arrays = [s.numpy() if isinstance(s, Tensor) else np.asarray(s) for s in samples]
    return Tensor(np.stack(arrays))

class DataLoader:
    def __init__(self, dataset, batch_size = 1, shuffle = False, drop_last = False,
                 seed = None, collate_fn = None):
        if (isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer))
                or batch_size <= 0):
            raise ValueError('batch_size must be a positive integer')

        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.collate_fn = defaultCollate if collate_fn is None else collate_fn
        self._rng = np.random.default_rng(seed)

    def __len__(self):
        full, rest = divmod(len(self.dataset), self.batch_size)
        return full + (1 if rest and not self.drop_last else 0)

    def _generators(self):
        found = [self._rng]
        dataset = self.dataset
        while hasattr(dataset, 'dataset'):
            dataset = dataset.dataset

        pending = [getattr(dataset, 'transform', None), getattr(dataset, 'target_transform', None)]
        while pending:
            transform = pending.pop(0)
            if hasattr(transform, '_rng'):
                found.append(transform._rng)
            pending.extend(getattr(transform, 'transforms', []))
        return found

    def rngState(self):
        return [g.bit_generator.state for g in self._generators()]

    def setRngState(self, states):
        generators = self._generators()
        if len(states) != len(generators):
            raise ValueError('Saved random state doesn\'t match this DataLoader')
        for generator, state in zip(generators, states):
            generator.bit_generator.state = state

    def __iter__(self):
        size = len(self.dataset)
        order = self._rng.permutation(size) if self.shuffle else np.arange(size)

        for batch in range(len(self)):
            indices = order[batch * self.batch_size:(batch + 1) * self.batch_size]
            yield self.collate_fn([self.dataset[int(i)] for i in indices])