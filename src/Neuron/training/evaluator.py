from collections.abc import Mapping
import numpy as np
from ..core.gradMode import noGrad

def unpackBatch(batch):
    if isinstance(batch, Mapping):
        if set(batch) != {'inputs', 'targets'}:
            raise ValueError(f'Dictionary batches need the keys inputs and targets, got {list(batch)}')
        return batch['inputs'], batch['targets']
    if not isinstance(batch, (tuple, list)) or len(batch) != 2:
        raise ValueError('Batches must be (inputs, targets)')
    return batch[0], batch[1]

class Average:
    def __init__(self, criterion, metrics):
        self.criterion = criterion
        self.metrics = dict(metrics or {})
        if 'loss' in self.metrics:
            raise ValueError('\'loss\' is reserved, give the metric another name')
        if criterion is not None and getattr(criterion, 'reduction', 'mean') == 'none':
            raise ValueError('Use a criterion with reduction \'mean\' or \'sum\'')
        self.totals = {}
        self.count = 0

    def add(self, outputs, targets, loss = None):
        size = len(targets)
        self.count += size

        if loss is not None:
            summed = getattr(self.criterion, 'reduction', 'mean') == 'sum'
            value = loss.item() * (1 if summed else size)
            self.totals['loss'] = self.totals.get('loss', 0.0) + value

        for name, metric in self.metrics.items():
            self.totals[name] = self.totals.get(name, 0.0) + metric(outputs, targets) * size

    def result(self):
        if self.count == 0:
            raise ValueError('The loader produced no batches')
        return {name: float(total / self.count) for name, total in self.totals.items()}

def evaluate(model, loader, criterion = None, metrics = None):
    average = Average(criterion, metrics)
    modes = [(module, module.training) for module in model.modules()]
    model.eval()

    try:
        with noGrad():
            for batch in loader:
                inputs, targets = unpackBatch(batch)
                outputs = model(inputs)
                loss = None if criterion is None else criterion(outputs, targets)
                average.add(outputs, targets, loss)
    finally:
        for module, mode in modes:
            module.training = mode

    return average.result()