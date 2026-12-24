from collections.abc import Mapping

import numpy as np

from ..core.tensor import Tensor

def defaultCollate(samples):
    first = samples[0]

    if isinstance(first, Mapping):
        return {key: defaultCollate([s[key] for s in samples]) for key in first}
    if isinstance(first, (tuple, list)):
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

    def __iter__(self):
        size = len(self.dataset)
        order = self._rng.permutation(size) if self.shuffle else np.arange(size)

        for batch in range(len(self)):
            indices = order[batch * self.batch_size:(batch + 1) * self.batch_size]
            yield self.collate_fn([self.dataset[int(i)] for i in indices])