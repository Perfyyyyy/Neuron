from Neuron.nn.module import Module

class Loss(Module):
    def __init__(self, reduction = 'mean'):
        super().__init__()

        if reduction not in ('none', 'mean', 'sum'):
            raise ValueError('reduction must be \'none\', \'mean\' or \'sum\'')
        self.reduction = reduction

    def reduce(self, values):
        if self.reduction == 'none':
            return values

        if self.reduction == 'sum':
            return values.sum()

        return values.mean()

    def extraRepresentation(self):
        return f'reduction = {self.reduction}'