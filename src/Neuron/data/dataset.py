import numpy as np
from ..core.tensor import Tensor


class Dataset:
    def __len__(self):
        raise NotImplementedError(f'{type(self).__name__}.__len__() must be implemented')

    def __getitem__(self, index):
        raise NotImplementedError(f'{type(self).__name__}.__getitem__() must be implemented')

    def __iter__(self):
        for index in range(len(self)):
            yield self[index]

def _normalizeIndex(index, length):
    if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
        raise TypeError('Dataset index must be an integer')
    if index < -length or index >= length:
        raise IndexError('Dataset index out of range')
    return int(index) % length

class TensorDataset(Dataset):
    def __init__(self, *arrays, transform = None, target_transform = None):
        if not arrays:
            raise ValueError('TensorDataset needs at least one array')

        self.arrays = tuple(a.numpy() if isinstance(a, Tensor) else np.array(a) for a in arrays)

        if any(a.ndim == 0 for a in self.arrays):
            raise ValueError('Arrays must have at least one dimension')
        if any(len(a) != len(self.arrays[0]) for a in self.arrays):
            raise ValueError('All arrays must have the same number of samples')
        if target_transform is not None and len(self.arrays) < 2:
            raise ValueError('target_transform needs a target array')

        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.arrays[0])

    def __getitem__(self, index):
        index = _normalizeIndex(index, len(self))
        sample = [np.array(a[index]) for a in self.arrays]

        if self.transform is not None:
            sample[0] = self.transform(sample[0])
        if self.target_transform is not None:
            sample[1] = self.target_transform(sample[1])
        return tuple(sample)

class Subset(Dataset):
    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = [_normalizeIndex(i, len(dataset)) for i in indices]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.dataset[self.indices[_normalizeIndex(index, len(self))]]

def randomSplit(dataset, lengths, seed = None):
    if any(isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 0 for n in lengths):
        raise ValueError('Split lengths must be non-negative integers')
    if sum(lengths) != len(dataset):
        raise ValueError(f'Split lengths must add up to {len(dataset)}')

    order = np.random.default_rng(seed).permutation(len(dataset))
    ends = np.cumsum(lengths)
    return [Subset(dataset, order[end - n:end]) for n, end in zip(lengths, ends)]