import numpy as np


def validateShape(shape):
    try:
        shape = tuple(shape)
    except TypeError:
        raise TypeError('Shape must be an iterable of integers')

    for dim in shape:
        if isinstance(dim, bool) or not isinstance(dim, (int, np.integer)):
            raise TypeError('Shape dimensions must be integers')

        if dim < 0:
            raise ValueError('Shape dimensions can\'t be negative')
    return tuple(int(dim) for dim in shape)

def checkShapesEqual(shape_a, shape_b):
    shape_a = validateShape(shape_a)
    shape_b = validateShape(shape_b)

    return shape_a == shape_b

def canBroadcastShape(shape_a, shape_b):
    shape_a = validateShape(shape_a)
    shape_b = validateShape(shape_b)

    for dim_a, dim_b in zip(reversed(shape_a), reversed(shape_b)):
        if (dim_a != dim_b and dim_a != 1 and dim_b != 1):
            return False

    return True

def broadcast_shapes(shape_a, shape_b):
    shape_a = validateShape(shape_a)
    shape_b = validateShape(shape_b)

    if not canBroadcastShape(shape_a, shape_b):
        raise ValueError(f'Shapes {shape_a} and {shape_b} can\'t be broadcasted together')

    max_dimensions = max(len(shape_a), len(shape_b))

    padded_a = ((1, ) * (max_dimensions - len(shape_a)) + shape_a)
    padded_b = ((1, ) * (max_dimensions - len(shape_b)) + shape_b)

    result = []

    for dim_a, dim_b in zip(padded_a, padded_b):

        if dim_a == 1:
            result.append(dim_b)
        else:
            result.append(dim_a)

    return tuple(result)

def sumShape(data, target_shape):
    
    data = np.asarray(data)
    target_shape = validateShape(target_shape)

    if data.ndim < len(target_shape):
        raise ValueError('Can\'t reduce to a shape with high dimensions')

    padded_shape = ((1, ) * (data.ndim - len(target_shape)) + target_shape)

    axes = []

    for axis, (current, target) in enumerate(zip(data.shape, padded_shape)):
        if target != 1 and target != current:
            raise ValueError(f'Can\'t reduce shape {data.shape} to {target_shape}')
        if target == 1 and current != 1:
            axes.append(axis)

    if axes:
        data = data.sum(axis = tuple(axes), keepdims = True)

    if len(target_shape) < data.ndim:
        data = data.reshape(target_shape)

    return data