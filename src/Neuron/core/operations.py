import copy
import string
import numpy as np
from . import Tensor
from .gradMode import isGradEnabled
# Required Functions:

def getitem(a, key):
    a = ensureTensor(a)
    key = copyKey(key)

    data = a.data[key]

    def backwardsFunc(grad):
        gradient = np.zeros_like(a.data)
        np.add.at(gradient, key, grad)
        accumulateGrad(a, gradient)
    return createResult(data, 'getitem', (a, ), backwardsFunc)

def copyKey(key):
    # private copy
    if isinstance(key, tuple):
        return tuple(copyKey(k) for k in key)
    if isinstance(key, Tensor):
        return key.numpy()
    return copy.deepcopy(key)

def ensurePair(a, b):
    def isScalar(x):
        return isinstance(x, (int, float)) and not isinstance(x, np.generic)

    if isinstance(a, Tensor) and isScalar(b) and np.issubdtype(a.dtype, np.floating):
        b = Tensor(np.asarray(b, dtype = a.dtype))
    elif isinstance(b, Tensor) and isScalar(a) and np.issubdtype(b.dtype, np.floating):
        a = Tensor(np.asarray(a, dtype = b.dtype))
    return ensureTensor(a), ensureTensor(b)

def rearrange(a, op, fn):
    a = ensureTensor(a)
    index = np.asarray(fn(np.arange(a.size).reshape(a.shape)))
    data = a.data.reshape(-1)[index]

    def backwardsFunc(grad):
        gradient = np.zeros(a.size, dtype = a.dtype)
        np.add.at(gradient, index.reshape(-1), grad.reshape(-1))
        accumulateGrad(a, gradient.reshape(a.shape))

    return createResult(data, op, (a, ), backwardsFunc)

def zeroGradient(a, op, data):
    def backwardsFunc(grad):
        accumulateGrad(a, np.zeros_like(a.data))

    return createResult(data, op, (a, ), backwardsFunc)

def ensureTensor(value):
    if isinstance(value, Tensor):
        return value

    return Tensor(value)

def clone(a):
    a = ensureTensor(a)
    data = a.data.copy()

    def backwardsFunc(grad):
        accumulateGrad(a, grad)
    return createResult(data, 'clone', (a, ), backwardsFunc)

def astype(a, dtype):
    a = ensureTensor(a)
    data = a.data.astype(dtype)

    def backwardsFunc(grad):
        accumulateGrad(a, grad)
    return createResult(data, 'astype', (a, ), backwardsFunc)

def normalizeAxes(a, axis):
    if a.ndim == 0:
        return ()
    
    if axis is None:
        return tuple(range(a.ndim))

    if isinstance(axis, (int, np.integer)):
        axes = (int(axis), )
    else:
        axes = tuple(axis)

    return tuple(ax % a.ndim for ax in axes)

def expandReductionGrad(grad, axes, keepdims):
    if not keepdims:
        for ax in sorted(axes):
            grad = np.expand_dims(grad, axis = ax)

    return grad

# Computational Metadata

def accumulateGrad(tensor, gradient):

    if not tensor.needsGradient:
        return

    from .shape import sumShape

    gradient = np.asarray(gradient, dtype = tensor.dtype)
    gradient = sumShape(gradient, tensor.shape)

    if tensor._grad is None:
        tensor._grad = gradient.copy()
    else:
        tensor._grad += gradient

def createResult(data, op, parents, backwardsFunc = None):
    parents = tuple(parents)
    needsGradient = (isGradEnabled() and any(parent.needsGradient for parent in parents) and np.issubdtype(np.asarray(data).dtype, np.floating))
    result = Tensor(data, needsGradient = needsGradient)

    if needsGradient:
        result._prev = parents
        result._op = op
        result.is_leaf = False
        versions = [t._version for t in parents]
        ownVersion = result._version

        def _backward(node):
            if node.grad is None:
                return

            if backwardsFunc is None:
                raise RuntimeError('Missing Backwards Function')

            if node._version != ownVersion or any(t._version != v for t, v in zip(parents, versions)):
                raise RuntimeError('A tensor needed for backward calculations was modified in place')
            backwardsFunc(node.grad)

        result._backward = _backward

    return result

# 1. Arithmetic Operations

def add(a, b):
    a, b = ensurePair(a, b)
    data = np.add(a.data, b.data)

    def backwardsFunc(grad):
        accumulateGrad(a, grad)
        accumulateGrad(b, grad)
    return createResult(data, 'add', (a, b), backwardsFunc)

def subtract(a, b):
    a, b = ensurePair(a, b)
    data = np.subtract(a.data, b.data)

    def backwardsFunc(grad):
        accumulateGrad(a, grad)
        accumulateGrad(b, -grad)

    return createResult(data, 'subtract', (a, b), backwardsFunc)


def multiply(a, b):
    a, b = ensurePair(a, b)
    data = np.multiply(a.data, b.data)

    def backwardsFunc(grad):
        accumulateGrad(a, grad * b.data)
        accumulateGrad(b, grad * a.data)
    return createResult(data, 'multiply', (a, b), backwardsFunc)

def divide(a, b):
    a, b = ensurePair(a, b)
    data = np.divide(a.data, b.data)

    def backwardsFunc(grad):
        accumulateGrad(a, grad / b.data)
        accumulateGrad(b, -grad * a.data / (b.data ** 2))
    return createResult(data, 'divide', (a, b), backwardsFunc)

def power(a, b):
    a, b = ensurePair(a, b)
    data = np.power(a.data, b.data)

    def backwardsFunc(grad):
        if a.needsGradient:
            exponent = b.data.astype(a.dtype)
            base = np.where(exponent == 0, 1, a.data)
            accumulateGrad(a, grad * exponent * np.power(base, exponent - 1))
        if b.needsGradient:
            logBase = np.log(np.where(a.data > 0, a.data, 1))
            slope = data * logBase
            undefined = (a.data < 0) | ((a.data == 0) & (b.data <= 0))
            slope = np.where(undefined, np.nan, slope)
            accumulateGrad(b, grad * slope)
    return createResult(data, 'power', (a, b), backwardsFunc)

def negative(a):
    a = ensureTensor(a)
    data = np.negative(a.data)

    def backwardsFunc(grad):
        accumulateGrad(a, -grad)

    return createResult(data, 'negative', (a, ), backwardsFunc)

def absolute(a):
    a = ensureTensor(a)
    data = np.abs(a.data)

    def backwardsFunc(grad):
        accumulateGrad(a, grad * np.sign(a.data))
    return createResult(data, 'absolute', (a, ), backwardsFunc)

def maximum(a, b):
    a, b = ensurePair(a, b)
    data = np.maximum(a.data, b.data)

    tie = 0.5 * (a.data == b.data)
    mask_a = (a.data > b.data) + tie
    mask_b = (b.data > a.data) + tie

    def backwardsFunc(grad):
        accumulateGrad(a, grad * mask_a)
        accumulateGrad(b, grad * mask_b)
    return createResult(data, 'maximum', (a, b), backwardsFunc)

def minimum(a, b):
    a, b = ensurePair(a, b)
    data = np.minimum(a.data, b.data)

    tie = 0.5 * (a.data == b.data)
    mask_a = (a.data < b.data) + tie
    mask_b = (b.data < a.data) + tie

    def backwardsFunc(grad):
        accumulateGrad(a, grad * mask_a)
        accumulateGrad(b, grad * mask_b)
    return createResult(data, 'minimum', (a, b), backwardsFunc)

def modulo(a, b):
    a, b = ensurePair(a, b)
    data = np.mod(a.data, b.data)

    def backwardsFunc(grad):
        accumulateGrad(a, grad)
        if b.needsGradient:
            accumulateGrad(b, -grad * np.floor(a.data / b.data))
    return createResult(data, 'modulo', (a, b), backwardsFunc)

def reciprocal(a):
    a = ensureTensor(a)
    data = 1.0 / a.data

    def backwardsFunc(grad):
        accumulateGrad(a, - grad / (a.data ** 2) )
    return createResult(data, 'reciprocal', (a, ), backwardsFunc)

def square(a):
    a = ensureTensor(a)
    data = np.square(a.data)

    def backwardsFunc(grad):
        accumulateGrad(a, grad * 2 * a.data)
    return createResult(data, 'square', (a, ), backwardsFunc)

def sqrt(a):
    a = ensureTensor(a)
    data = np.sqrt(a.data)

    def backwardsFunc(grad):
        accumulateGrad(a, grad / (2 * data))
    return createResult(data, 'sqrt', (a, ), backwardsFunc)

# 2. Comparison Operations:

def equal(a, b):
    a, b = ensureTensor(a), ensureTensor(b)
    return Tensor(np.equal(a.data, b.data))

def not_equal(a, b):
    a, b = ensureTensor(a), ensureTensor(b)
    return Tensor(np.not_equal(a.data, b.data))

def greater(a, b):
    a, b = ensureTensor(a), ensureTensor(b)
    return Tensor(np.greater(a.data, b.data))

def greater_equal(a, b):
    a, b = ensureTensor(a), ensureTensor(b)
    return Tensor(np.greater_equal(a.data, b.data))

def less(a, b):
    a, b = ensureTensor(a), ensureTensor(b)
    return Tensor(np.less(a.data, b.data))

def less_equal(a, b):
    a, b = ensureTensor(a), ensureTensor(b)
    return Tensor(np.less_equal(a.data, b.data))

# 3. Reduction Operations

def tensorSum(a, axis = None, keepdims = False):
    a = ensureTensor(a)
    data = np.sum(a.data, axis = axis, keepdims = keepdims)
    axes = normalizeAxes(a, axis)

    def backwardsFunc(grad):
        expanded = expandReductionGrad(grad, axes, keepdims)
        accumulateGrad(a, np.broadcast_to(expanded, a.shape))

    return createResult(data, 'sum', (a, ), backwardsFunc)

def mean(a, axis = None, keepdims = False):
    a = ensureTensor(a)
    data = np.mean(a.data, axis = axis, keepdims = keepdims)
    axes = normalizeAxes(a, axis)

    count = int(np.prod([a.shape[ax] for ax in axes]))

    def backwardsFunc(grad):
        expanded = expandReductionGrad(grad, axes, keepdims)
        accumulateGrad(a, np.broadcast_to(expanded / count, a.shape))
    return createResult(data, 'mean', (a, ), backwardsFunc)

def product(a, axis=None, keepdims = False):
    a = ensureTensor(a)
    data = np.prod(a.data, axis = axis, keepdims = keepdims)
    axes = normalizeAxes(a, axis)

    def backwardsFunc(grad):
        if not axes:
            accumulateGrad(a, grad)
            return
        zeroMask = (a.data == 0)
        zeroCount = np.sum(zeroMask, axis = axes, keepdims = True)

        nonZeroProduct = np.prod(np.where(zeroMask, 1, a.data), axis = axes, keepdims = True)
        derivative = np.zeros_like(a.data, dtype = np.result_type(a.data, grad))
        np.divide(nonZeroProduct, a.data, out = derivative, where =~ zeroMask)
        derivative = np.where(zeroCount == 0, derivative, np.where((zeroCount == 1) & zeroMask, nonZeroProduct, 0))
        expandedGradient = expandReductionGrad(grad, axes, keepdims)
        accumulateGrad(a, expandedGradient * derivative)

    return createResult(data, 'product', (a, ), backwardsFunc)

def tensorMax(a, axis=None, keepdims = False):
    a = ensureTensor(a)
    data = np.max(a.data, axis = axis, keepdims = keepdims)
    axes = normalizeAxes(a, axis)

    def backwardsFunc(grad):
        expandedGradient = expandReductionGrad(grad, axes, keepdims)
        maximumValues = np.max(a.data, axis = axes, keepdims = True)
        mask = (a.data == maximumValues)
        count = np.sum(mask, axis = axes, keepdims = True)
        gradient = expandedGradient * mask / count
        accumulateGrad(a, gradient)

    return createResult(data, 'max', (a, ), backwardsFunc)

def tensorMin(a, axis = None, keepdims = False):
    a = ensureTensor(a)
    data = np.min(a.data, axis = axis, keepdims = keepdims)
    axes = normalizeAxes(a, axis)

    def backwardsFunc(grad):
        expandedGradient = expandReductionGrad(grad, axes, keepdims)
        minimumValues = np.min(a.data, axis = axes, keepdims = True)
        mask = (a.data == minimumValues)
        count = np.sum(mask, axis = axes, keepdims = True)
        gradient = expandedGradient * mask / count
        accumulateGrad(a, gradient)
    return createResult(data, 'min', (a, ), backwardsFunc)

def argmax(a, axis = None, keepdims = False):
    a = ensureTensor(a)
    return Tensor(np.argmax(a.data, axis = axis, keepdims = keepdims))

def argmin(a, axis = None, keepdims = False):
    a = ensureTensor(a)
    return Tensor(np.argmin(a.data, axis = axis, keepdims = keepdims))

def std(a, axis = None, keepdims = False):
    a = ensureTensor(a)
    data = np.std(a.data, axis = axis, keepdims = keepdims)
    axes = normalizeAxes(a, axis)
    count = int(np.prod([a.shape[ax] for ax in axes]))

    def backwardsFunc(grad):
        expandedGradient = expandReductionGrad(grad, axes, keepdims)
        stdValues = np.std(a.data, axis = axes, keepdims = True)
        
        meanValues = np.mean(a.data, axis = axes, keepdims = True)
        safe = np.where(stdValues == 0, 1, stdValues)
        gradient = expandedGradient * np.where(stdValues == 0, 0, (a.data - meanValues) / (count * safe))
        accumulateGrad(a, gradient)

    return createResult(data, 'std', (a, ), backwardsFunc)

def variance(a, axis = None, keepdims = False):
    a = ensureTensor(a)
    data = np.var(a.data, axis = axis, keepdims = keepdims)
    axes = normalizeAxes(a, axis)
    count = int(np.prod([a.shape[ax] for ax in axes]))

    def backwardsFunc(grad):
        expandedGradient = expandReductionGrad(grad, axes, keepdims)
        meanValues = np.mean(a.data, axis = axes, keepdims = True)
        gradient = (expandedGradient * 2 * (a.data - meanValues) / count)
        accumulateGrad(a, gradient)

    return createResult(data, 'variance', (a, ), backwardsFunc)

def norm(a, axis = None, keepdims = False):
    a = ensureTensor(a)
    data = np.linalg.norm(a.data, axis = axis, keepdims = keepdims)
    axes = normalizeAxes(a, axis)

    def backwardsFunc(grad):
        expandedGradient = expandReductionGrad(grad, axes, keepdims)
        normValues = np.linalg.norm(a.data, axis = axis, keepdims = True)

        safe = np.where(normValues == 0, 1, normValues)
        gradient = expandedGradient * a.data / safe
        accumulateGrad(a, gradient)
    
    return createResult(data, 'norm', (a, ), backwardsFunc) 


# 4. Matrix and Linear Algebra Operations

def matmul(a, b):
    a, b = ensureTensor(a), ensureTensor(b)
    data = np.matmul(a.data, b.data)

    def backwardsFunc(grad):
        a_data = a.data
        b_data = b.data

        if a_data.ndim == 1 and b_data.ndim == 1:
            grad_a = grad * b_data
            grad_b = grad * a_data

            accumulateGrad(a, grad_a)
            accumulateGrad(b, grad_b)

            return

        if a_data.ndim == 1:
            a_data = np.expand_dims(a_data, axis = -2)

        if b_data.ndim == 1:
            b_data = np.expand_dims(b_data, axis = -1)

        grad_matrix = grad

        if a.ndim == 1:
            grad_matrix = np.expand_dims(grad_matrix, axis = -2)

        if b.ndim == 1:
            grad_matrix = np.expand_dims(grad_matrix, axis = -1)

        grad_a = np.matmul(grad_matrix, np.swapaxes(b_data, -1, -2))
        grad_b = np.matmul(np.swapaxes(a_data, -1, -2), grad_matrix)

        if a.ndim == 1:
            grad_a = np.squeeze(grad_a, axis = -2)

        if b.ndim == 1:
            grad_b = np.squeeze(grad_b, axis = -1)

        accumulateGrad(a, grad_a)
        accumulateGrad(b, grad_b)

    return createResult(data, 'matmul', (a, b), backwardsFunc)

def dot(a, b):
    a, b = ensurePair(a, b)
    if a.ndim == 0 or b.ndim == 0:
        return multiply(a, b)
    if b.ndim <= 2:
        return matmul(a, b)

    letters = string.ascii_letters
    left = letters[:a.ndim]
    right = list(letters[a.ndim:a.ndim + b.ndim])
    right[-2] = left[-1]
    right = ''.join(right)
    out = left[:-1] + right[:-2] + right[-1]
    return einsum(f'{left}, {right} -> {out}', a, b)

def transpose(a, axes = None):
    a = ensureTensor(a)
    data = np.transpose(a.data, axes)
    inverseAxes = None if axes is None else np.argsort([ax % a.ndim for ax in axes])

    def backwardsFunc(grad):
        accumulateGrad(a, np.transpose(grad, inverseAxes))
    return createResult(data, 'transpose', (a, ), backwardsFunc)

def inverse(a):
    a = ensureTensor(a)
    data = np.linalg.inv(a.data)

    def backwardsFunc(grad):
        inverseT = np.swapaxes(data, -1, -2)
        accumulateGrad(a, -inverseT @ grad @ inverseT)
    return createResult(data, 'inverse', (a, ), backwardsFunc)

def determinant(a):
    a = ensureTensor(a)
    data = np.linalg.det(a.data)

    def backwardsFunc(grad):
        u, sv, vt = np.linalg.svd(a.data)
        others = np.stack([np.prod(np.delete(sv, i, axis = -1), axis = -1) for i in range(sv.shape[-1])], axis = -1)
        sign = np.linalg.det(u) * np.linalg.det(vt)
        cofactor = (u * others[..., None, :]) @ vt * sign[..., None, None]
        accumulateGrad(a, grad[..., None, None] * cofactor)
    return createResult(data, 'determinant', (a, ), backwardsFunc)

def diagonal(a, offset = 0, axis1 = -2, axis2 = -1):
    return rearrange(a, 'diagonal', lambda x: np.diagonal(x, offset, axis1, axis2))

def trace(a, offset = 0, axis1 = -2, axis2 = -1):
    return tensorSum(diagonal(a, offset, axis1, axis2), axis = -1)

def outer(a, b):
    a, b = ensureTensor(a), ensureTensor(b)
    return multiply(reshape(a, (a.size, 1)), reshape(b, (1, b.size)))

def einsum(equation, *operands):
    operands = [ensureTensor(x) for x in operands]
    data = np.einsum(equation, *(x.data for x in operands))

    lhs, arrow, output = equation.replace(' ', '').partition('->')
    terms = lhs.split(',')
    spare = [c for c in string.ascii_letters if c not in equation]
    sizes = [x.ndim - len(t.replace('...', '')) if '...' in t else 0 for t, x in zip(terms, operands)]
    longest = max(sizes)
    dots = ''.join(spare[:longest])
    if not arrow:
        named = lhs.replace('...', '').replace(',', '')
        output = dots + ''.join(sorted(c for c in set(named) if named.count(c) == 1))
    else:
        output = output.replace('...', dots)
    terms = [t.replace('...', dots[longest - n:]) for t, n in zip(terms, sizes)]

    def backwardsFunc(grad):
        for i, (term, operand) in enumerate(zip(terms, operands)):
            if not operand.needsGradient:
                continue

            otherTerms = [t for j, t in enumerate(terms) if j != i]
            others = [x.data for j, x in enumerate(operands) if j != i]
            present = set(output + ''.join(otherTerms))
            unique = ''.join(dict.fromkeys(term))
            kept = ''.join(c for c in unique if c in present)

            g = np.einsum(','.join([output, *otherTerms]) + '->' + kept, grad, *others)

            for axis, c in enumerate(unique):
                if c not in kept:
                    g = np.expand_dims(g, axis)
            for axis, c in enumerate(unique):
                if operand.shape[term.index(c)] == 1 and g.shape[axis] != 1:
                    g = g.sum(axis = axis, keepdims = True)

            if not unique:
                accumulateGrad(operand, g)
                continue

            full = np.zeros(operand.shape, dtype = operand.dtype)
            view = np.einsum(f'{term} -> {unique}', full)
            view[...] = g
            accumulateGrad(operand, full)
    return createResult(data, 'einsum', operands, backwardsFunc)

# 5. Shape Manipulation Operations

def reshapeLike(a, op, data):
    def backwardsFunc(grad):
        accumulateGrad(a, grad.reshape(a.shape))
    return createResult(data, op, (a, ), backwardsFunc)

def reshape(a, shape):
    a = ensureTensor(a)
    return reshapeLike(a, 'reshape', np.reshape(a.data, shape))

def flatten(a):
    a = ensureTensor(a)
    return reshapeLike(a, 'flatten', a.data.reshape(-1))

def squeeze(a, axis = None):
    a = ensureTensor(a)
    return reshapeLike(a, 'squeeze', np.squeeze(a.data, axis = axis))

def expandDims(a, axis):
    a = ensureTensor(a)
    return reshapeLike(a, 'expandDims', np.expand_dims(a.data, axis = axis))

def permute(a, axes = None):
    return transpose(a, axes)

def concatenate(tensors, axis = 0):
    tensors = [ensureTensor(x) for x in tensors]
    if axis is None:
        tensors = [flatten(x) for x in tensors]
        axis = 0
    data = np.concatenate([x.data for x in tensors], axis = axis)

    def backwardsFunc(grad):
        ends = np.cumsum([x.shape[axis] for x in tensors])[:-1]
        for tensor, part in zip(tensors, np.split(grad, ends, axis = axis)):
            accumulateGrad(tensor, part)
    return createResult(data, 'concatenate', tensors, backwardsFunc)

def stack(tensors, axis = 0):
    tensors = [ensureTensor(x) for x in tensors]
    data = np.stack([x.data for x in tensors], axis = axis)

    def backwardsFunc(grad):
        for tensor, part in zip(tensors, np.moveaxis(grad, axis, 0)):
            accumulateGrad(tensor, part)
    return createResult(data, 'stack', tensors, backwardsFunc)

def split(a, indices_or_sections, axis = 0):
    a = ensureTensor(a)
    positions = np.split(np.arange(a.shape[axis]), indices_or_sections)
    before = (slice(None), ) * (axis % a.ndim)
    return [getitem(a, before + (p, )) for p in positions]

def repeat(a, repeats, axis = None):
    return rearrange(a, 'repeat', lambda x: np.repeat(x, repeats, axis = axis))

def tile(a, reps):
    return rearrange(a, 'tile', lambda x: np.tile(x, reps))


# 6. Broadcasting Operations

def broadcast_to(a, shape):
    a = ensureTensor(a)
    data = np.broadcast_to(a.data, shape)

    def backwardsFunc(grad):
        accumulateGrad(a, grad)
    return createResult(data, 'broadcast_to', (a, ), backwardsFunc)

def broadcast_tensors(tensors):
    tensors = [ensureTensor(x) for x in tensors]
    shape = np.broadcast_shapes(*(x.shape for x in tensors))
    return [broadcast_to(x, shape) for x in tensors]


# 7. Mathematical Functions

def exp(a):
    a = ensureTensor(a)
    data = np.exp(a.data)

    def backwardsFunc(grad):
        accumulateGrad(a, grad * data)

    return createResult(data, 'exp', (a, ), backwardsFunc)

def log(a):
    a = ensureTensor(a)
    data = np.log(a.data)

    def backwardsFunc(grad):
        accumulateGrad(a, grad / a.data)
    return createResult(data, 'log', (a, ), backwardsFunc)

def log2(a):
    a = ensureTensor(a)
    data = np.log2(a.data)

    def backwardsFunc(grad):
        accumulateGrad(a, grad / (a.data * np.log(2)))
    return createResult(data, 'log2', (a, ), backwardsFunc)

def log10(a):
    a = ensureTensor(a)
    data = np.log10(a.data)

    def backwardsFunc(grad):
        accumulateGrad(a, grad / (a.data * np.log(10)))
    return createResult(data, 'log10', (a, ), backwardsFunc)

def log1p(a):
    a = ensureTensor(a)
    data = np.log1p(a.data)

    def backwardsFunc(grad):
        accumulateGrad(a, grad / (1 + a.data))
    return createResult(data, 'log1p', (a, ), backwardsFunc)

def ceil(a):
    a = ensureTensor(a)
    return zeroGradient(a, 'ceil', np.ceil(a.data))

def floor(a):
    a = ensureTensor(a)
    return zeroGradient(a, 'floor', np.floor(a.data))

def tensorRound(a, decimals = 0):
    a = ensureTensor(a)
    return zeroGradient(a, 'round', np.round(a.data, decimals = decimals))

def sign(a):
    a = ensureTensor(a)
    return zeroGradient(a, 'sign', np.sign(a.data))

def clip(a, min_value, max_value):
    a = ensureTensor(a)
    data = np.clip(a.data, min_value, max_value)

    def backwardsFunc(grad):
        accumulateGrad(a, grad * (data == a.data))
    return createResult(data, 'clip', (a, ), backwardsFunc)

def sin(a):
    a = ensureTensor(a)
    data = np.sin(a.data)

    def backwardsFunc(grad):
        accumulateGrad(a, grad * np.cos(a.data))
    return createResult(data, 'sin', (a, ), backwardsFunc)

def cos(a):
    a = ensureTensor(a)
    data = np.cos(a.data)

    def backwardsFunc(grad):
        accumulateGrad (a, -grad * np.sin(a.data))
    return createResult(data, 'cos', (a, ), backwardsFunc)

def tan(a):
    a = ensureTensor(a)
    data = np.tan(a.data)

    def backwardsFunc(grad):
        accumulateGrad(a, grad / ((np.cos(a.data)) ** 2))
    return createResult(data, 'tan', (a, ), backwardsFunc)

def arcsin(a):
    a = ensureTensor(a)
    data = np.arcsin(a.data)

    def backwardsFunc(grad):
        accumulateGrad(a, grad / np.sqrt(1 - a.data ** 2))
    return createResult(data, 'arcsin', (a,), backwardsFunc)

def arccos(a):
    a = ensureTensor(a)
    data = np.arccos(a.data)

    def backwardsFunc(grad):
        accumulateGrad(a, -grad / np.sqrt(1 - a.data ** 2))
    return createResult(data, 'arccos', (a, ), backwardsFunc)

def arctan(a):
    a = ensureTensor(a)
    data = np.arctan(a.data)

    def backwardsFunc(grad):
        accumulateGrad(a, grad / (1 + a.data ** 2))
    return createResult(data, 'arctan', (a, ), backwardsFunc)

def sinh(a):
    a = ensureTensor(a)
    data = np.sinh(a.data)

    def backwardsFunc(grad):
        accumulateGrad(a, grad * np.cosh(a.data))
    return createResult(data, 'sinh', (a, ), backwardsFunc)

def cosh(a):
    a = ensureTensor(a)
    data = np.cosh(a.data)

    def backwardsFunc(grad):
        accumulateGrad(a, grad * np.sinh(a.data))
    return createResult(data, 'cosh', (a, ), backwardsFunc)

def tanh(a):
    a = ensureTensor(a)
    data = np.tanh(a.data)

    def backwardsFunc(grad):
        accumulateGrad(a, grad * (1 - data ** 2))
    return createResult(data, 'tanh', (a, ), backwardsFunc)

def arcsinh(a):
    a = ensureTensor(a)
    data = np.arcsinh(a.data)

    def backwardsFunc(grad):
        accumulateGrad(a, grad / (np.sqrt(a.data ** 2 + 1)))
    return createResult(data, 'arcsinh', (a, ), backwardsFunc)

def arccosh(a):
    a = ensureTensor(a)
    data = np.arccosh(a.data)

    def backwardsFunc(grad):
        accumulateGrad(a, grad / (np.sqrt(a.data ** 2 - 1)))
    return createResult(data, 'arccosh', (a, ), backwardsFunc)

def arctanh(a):
    a = ensureTensor(a)
    data = np.arctanh(a.data)

    def backwardsFunc(grad):
        accumulateGrad(a, grad / (1 - a.data ** 2))
    return createResult(data, 'arctanh', (a, ), backwardsFunc)

def sigmoid(a):
    a = ensureTensor(a)
    e = np.exp(-np.abs(a.data))
    data = np.where(a.data >= 0, 1 / (1 + e), e / (1 + e))

    def backwardsFunc(grad):
        accumulateGrad(a, grad * data * (1 - data))
    return createResult(data, 'sigmoid', (a, ), backwardsFunc)