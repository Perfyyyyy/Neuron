import numpy as np
from ..core.tensor import Tensor

class Parameter(Tensor):
    def __init__(self, data, needsGradient = True):
        if isinstance(data, Tensor):
            data = data.numpy()

        array = np.asarray(data)

        if not np.issubdtype(array.dtype, np.floating):
            raise TypeError('Parameter data must be a floating-point')

        super().__init__(array, needsGradient = needsGradient)

    def __repr__(self):
        return f'Parameter({self.data!r}, dtype = {self.dtype}, needsGradient = {self.needsGradient})'