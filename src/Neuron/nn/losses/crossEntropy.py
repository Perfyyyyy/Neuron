import numpy as np
from .loss import Loss
from Neuron.core.tensor import Tensor
from Neuron.core import operations as ops

class CrossEntropyLoss(Loss):
    def forward(self, prediction, target):
        if not isinstance(prediction, Tensor):
            prediction = Tensor(prediction)

        if prediction.ndim < 1:
            raise ValueError('CrossEntropyLoss expects logits with a class dimensions')

        if not isinstance(target, Tensor):
            target_array = np.asarray(target)
        else:
            target_array = target.data

        expected_target_shape = prediction.shape[:-1]

        if target_array.shape != expected_target_shape:
            raise ValueError(f'Target shape must be {expected_target_shape} but received {target_array.shape}')

        if not np.issubdtype(target_array.dtype, np.integer):
            raise TypeError('CrossEntropyLoss targets must have an integer dtype')

        classes = prediction.shape[-1]

        if classes <= 0:
            raise ValueError('The class dimension must not be empty')

        labels = target_array.reshape(-1).astype(np.intp, copy = False)
        if np.any(labels < 0) or np.any(labels >= classes):
            raise ValueError('Target class index is out of range')

        flat_logits = prediction.reshape((-1, classes))
        shifted = (flat_logits - ops.tensorMax(flat_logits, axis = -1, keepdims = True))
        log_partition = ops.log(ops.tensorSum(ops.exp(shifted), axis = -1, keepdims = True))
        log_probabilities = shifted - log_partition
        rows = np.arange(labels.size, dtype = np.intp)
        selected_log_probabilities = (log_probabilities[rows, labels])
        per_item_loss = (-selected_log_probabilities).reshape(expected_target_shape)

        return self.reduce(per_item_loss)