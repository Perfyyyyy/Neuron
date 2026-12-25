import numpy as np

def _noop(node):
    pass

def _rejectExtra(dtype, out):
    if dtype is not None or out is not None:
        raise TypeError('dtype and out are not supported')


class Tensor:
    __array_ufunc__ = None
    __hash__ = object.__hash__

    def __init__(self, data, needsGradient=False):
        
        self._data: np.ndarray = np.array(data)
        self._data.flags.writeable = False
        
        if not isinstance(needsGradient, (bool, np.bool_)):
            raise TypeError("needsGradient must be a boolean")
        
        if needsGradient and not np.issubdtype(self._data.dtype, np.floating):
            raise TypeError("Only floating-point Tensors can require gradients.")
        
        self.needsGradient: bool = bool(needsGradient)
        self._grad: np.ndarray | None = None
        self.is_leaf = True

        self._prev: tuple = ()
        self._op: str | None = None
        self._backward = _noop
        self._version = 0

    @property
    def data(self):
        view = self._data.view()
        view.flags.writeable = False
        return view

    @data.setter
    def data(self, value):
        value = np.array(value)

        if self.needsGradient and not np.issubdtype(value.dtype, np.floating):
            raise TypeError('Only floating-point tensors can require gradients')
        if value.shape != self._data.shape:
            self._grad = None
        elif self._grad is not None:
            self._grad = self._grad.astype(value.dtype)

        value.flags.writeable = False
        self._data = value
        self._version += 1

    # Data type
    @property
    def dtype(self):
        return self.data.dtype

    def astype(self, dtype):
        from . import operations
        return operations.astype(self, dtype)

    # Shape information
    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    @property
    def size(self):
        return self.data.size

    # Data conversion
    def tolist(self):
        return self.data.tolist()

    def numpy(self):
        return self.data.copy()

    def item(self):
        return self.data.item()

    # Representation
    def __repr__(self):
        return (
            f"Tensor({self.data!r}, "
            f"dtype={self.dtype}, "
            f"needsGradient={self.needsGradient})"
        )

    def __str__(self):
        return str(self.data)

    # Copying
    def copy(self):
        return Tensor(self.data.copy(), needsGradient = self.needsGradient)

    def clone(self):
        from . import operations
        return operations.clone(self)

    # Fill
    def fill(self, value):
        newData = self._data.copy()
        newData.fill(value)
        newData.flags.writeable = False
        self._data = newData
        self._version += 1

    def zero_(self):
        self.fill(0)

    # Detach

    def detach(self):
        return Tensor(self.data.copy(), needsGradient = False)

    def __getitem__(self, key):
        from . import operations
        return operations.getitem(self, key)

    # Gradient Management

    @property
    def grad(self):
        return self._grad

    @grad.setter
    def grad(self, value):

        if value is None:
            self._grad = None
            return 

        if not self.needsGradient:
            raise ValueError('This Tensor doesn\'t require gradients.')

        gradient = np.asarray(value, dtype = self.data.dtype)

        if gradient.shape != self.shape:
            raise ValueError('Gradient shape must match Tensor shape')

        self._grad = gradient.copy()

    def zero_grad(self):
        self.grad = None

    # Backward

    def backwardPropagation(self, gradient = None):
        if not self.needsGradient:
            raise RuntimeError('The tensor doesn\'t require gradients')

        if gradient is None:
            if self.ndim != 0:
                raise RuntimeError('A gradient is required for non-scalar tensors')
            gradient = np.ones_like(self.data)
        else:
            gradient = np.asarray(gradient, dtype = self.data.dtype)

        if gradient.shape != self.shape:
            raise ValueError(f'Gradient shape {gradient.shape} doesn\'t match tensor shape {self.shape}')

        graphOrder = []
        visited = set()

        stack = [(self, False)]
        while stack:
            tensor, expanded = stack.pop()
            if expanded:
                graphOrder.append(tensor)
            elif tensor not in visited:
                visited.add(tensor)
                stack.append((tensor, True))
                stack.extend((parent, False) for parent in tensor._prev)

        for tensor in graphOrder:
            if not tensor.is_leaf:
                tensor._grad = None

        from . import operations
        operations.accumulateGrad(self, gradient)

        for tensor in reversed(graphOrder):
            if tensor.needsGradient:
                tensor._backward(tensor)

    # Operator Overloading

    def __add__(self, other):
        from . import operations
        return operations.add(self, other)

    def __radd__(self, other):
        from . import operations
        return operations.add(other, self)

    def __sub__(self, other):
        from . import operations
        return operations.subtract(self, other)

    def __rsub__(self, other):
        from . import operations
        return operations.subtract(other, self)

    def __mul__(self, other):
        from . import operations
        return operations.multiply(self, other)

    def __rmul__(self, other):
        from . import operations
        return operations.multiply(other, self)

    def __truediv__(self, other):
        from . import operations
        return operations.divide(self, other)

    def __rtruediv__(self, other):
        from . import operations
        return operations.divide(other, self)

    def __mod__(self, other):
        from . import operations
        return operations.modulo(self, other)

    def __rmod__(self, other):
        from . import operations
        return operations.modulo(other, self)

    def __pow__(self, other):
        from . import operations
        return operations.power(self, other)

    def __rpow__(self, other):
        from . import operations
        return operations.power(other, self)

    def __neg__(self):
        from . import operations
        return operations.negative(self)

    def __abs__(self):
        from . import operations
        return operations.absolute(self)

    def __eq__(self, other):
        from . import operations
        return operations.equal(self, other)

    def __ne__(self, other):
        from . import operations
        return operations.not_equal(self, other)

    def __lt__(self, other):
        from . import operations
        return operations.less(self, other)

    def __le__(self, other):
        from . import operations
        return operations.less_equal(self, other)

    def __gt__(self, other):
        from . import operations
        return operations.greater(self, other)

    def __ge__(self, other):
        from . import operations
        return operations.greater_equal(self, other)

    def __matmul__(self, other):
        from . import operations
        return operations.matmul(self, other)

    def __rmatmul__(self, other):
        from . import operations
        return operations.matmul(other, self)

    def sum(self, axis = None, keepdims = False, dtype = None, out = None):
        from . import operations
        _rejectExtra(dtype, out)
        return operations.tensorSum(self, axis, keepdims)

    def mean(self, axis = None, keepdims = False, dtype = None, out = None):
        from . import operations
        _rejectExtra(dtype, out)
        return operations.mean(self, axis, keepdims)

    def prod(self, axis = None, keepdims = False, dtype = None, out = None):
        from . import operations
        _rejectExtra(dtype, out)
        return operations.product(self, axis, keepdims)

    def max(self, axis = None, keepdims = False, out = None):
        from . import operations
        _rejectExtra(None, out)
        return operations.tensorMax(self, axis, keepdims)

    def min(self, axis = None, keepdims = False, out = None):
        from . import operations
        _rejectExtra(None, out)
        return operations.tensorMin(self, axis, keepdims)

    def reshape(self, *shape, order = 'C'):
        from . import operations
        if order != 'C':
            raise ValueError('Only order C is supported')
        if len(shape) == 1:
            shape = shape[0]
        return operations.reshape(self, shape)

    def transpose(self, *axes):
        from . import operations
        if len(axes) == 1 and (axes[0] is None or not isinstance(axes[0], (int, np.integer))):
            axes = axes[0]
        return operations.transpose(self, axes or None)

    @property
    def T(self):
        return self.transpose()

    def flatten(self):
        from . import operations
        return operations.flatten(self)

    def squeeze(self, axis = None):
        from . import operations
        return operations.squeeze(self, axis)

    # Tensor Interoperability

    def __len__(self):
        return len(self.data)

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def __array__(self, dtype = None, copy = None):
        if self.needsGradient:
            raise TypeError('Numpy conversion would drop the gradient graph use .numpy()')
        array = np.asarray(self.data, dtype = dtype)

        if copy is True:
            return array.copy()

        if copy is False and not np.shares_memory(array, self.data):
            raise ValueError('Cannot avoid copying the Tensor data.')

        return array

    def __bool__(self):
        if self.size != 1:
            raise ValueError('The truth value of a Tensor with more than one element is ambiguous.')

        return bool(self.data.item())
    