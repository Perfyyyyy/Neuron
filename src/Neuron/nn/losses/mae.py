from .loss import Loss
from Neuron.core.tensor import Tensor
from Neuron.core import operations as ops

class L1Loss(Loss):
    def forward(self, prediction, target):
        if not isinstance(prediction, Tensor):
            prediction = Tensor(prediction)

        if not isinstance(target, Tensor):
            target = Tensor(target)

        if prediction.shape != target.shape:
            raise ValueError(f'Prediction shape {prediction.shape} must match target shape {target.shape}')

        return self.reduce(ops.absolute(prediction - target))

MAELoss = L1Loss