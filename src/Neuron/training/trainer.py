import math
import numpy as np
from ..nn.optim import ReduceLROnPlateau
from ..serialization import saveCheckpoint, loadCheckpoint
from .evaluator import Average, evaluate, unpackBatch


class Trainer:
    def __init__(self, model, optimizer, criterion, metrics=None, logger=None, scheduler=None):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.metrics = dict(metrics or {})
        self.logger = logger
        self.scheduler = scheduler
        self.epoch = 0
        self.best_loss = math.inf
        self.waited = 0
        self.history = []

    def trainEpoch(self, loader):
        average = Average(self.criterion, self.metrics)
        self.model.train()

        for batch in loader:
            inputs, targets = unpackBatch(batch)
            self.optimizer.zeroGrad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs, targets)
            if not np.isfinite(loss.item()):
                raise FloatingPointError(f'Loss became {loss.item()} in epoch {self.epoch + 1}')

            loss.backwardPropagation()
            self.optimizer.step()
            average.add(outputs, targets, loss)

        return average.result()

    def evaluate(self, loader):
        return evaluate(self.model, loader, self.criterion, self.metrics)

    def fit(self, train_loader, valid_loader=None, epochs=1, checkpoint_path=None,
            patience=None):
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs <= 0:
            raise ValueError('epochs must be a positive integer')
        if patience is not None and (valid_loader is None or patience <= 0):
            raise ValueError('patience must be positive and needs a valid_loader')
        if patience is not None and self.waited >= patience:
            self.waited = 0

        for _ in range(epochs):
            record = {f'train_{k}': v for k, v in self.trainEpoch(train_loader).items()}
            self.epoch += 1
            improved = valid_loader is None

            if valid_loader is not None:
                results = self.evaluate(valid_loader)
                record.update({f'valid_{k}': v for k, v in results.items()})
                if results['loss'] < self.best_loss:
                    self.best_loss = results['loss']
                    improved = True
                    self.waited = 0
                else:
                    self.waited += 1

            lr = getattr(self.optimizer, 'lr', None)
            if self.scheduler is not None:
                record['lr'] = lr
                if isinstance(self.scheduler, ReduceLROnPlateau):
                    self.scheduler.step(record.get('valid_loss', record['train_loss']))
                else:
                    self.scheduler.step()

            self.history.append({'epoch': self.epoch, **record})
            if self.logger is not None:
                values = '  '.join(f'{k}={v:.2e}' if k == 'lr' else f'{k}={v:.4f}' for k, v in record.items())
                self.logger.info(f'epoch {self.epoch}  {values}')

            if checkpoint_path is not None and improved:
                self.save(checkpoint_path, train_loader)

            if patience is not None and self.waited >= patience:
                if self.logger is not None:
                    self.logger.info(f'stopping early after epoch {self.epoch}')
                break

        return self.history

    def save(self, path, loader=None):
        random = {'model': self.model.rngState()}
        if hasattr(loader, 'rngState'):
            random['loader'] = loader.rngState()
        extra = {
            'waited': self.waited,
            'history': self.history,
        }
        if self.scheduler is not None:
            extra['scheduler'] = self.scheduler.stateDict()

        saveCheckpoint(path, self.model, self.optimizer, epoch=self.epoch,
                       best_loss=self.best_loss, random=random, **extra)

    def load(self, path, loader=None):
        extra = loadCheckpoint(path, self.model, self.optimizer)
        self.epoch = extra.get('epoch', 0)
        self.best_loss = extra.get('best_loss', math.inf)
        self.waited = extra.get('waited', 0)
        self.history = extra.get('history', [])
        if self.scheduler is not None and 'scheduler' in extra:
            self.scheduler.loadStateDict(extra['scheduler'])
        random = extra.get('random', {})
        self.model.setRngState(random.get('model', {}))
        if loader is not None and 'loader' in random:
            loader.setRngState(random['loader'])
        return self
