from .loss import Loss
from .mse import MSELoss
from .mae import L1Loss, MAELoss
from .crossEntropy import CrossEntropyLoss

__all__ = ['Loss', 'MSELoss', 'L1Loss', 'MAELoss', 'CrossEntropyLoss']