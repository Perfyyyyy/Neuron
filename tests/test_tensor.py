"""Tests for the Tensor / autograd library.  Run:  python -m pytest tests -q
Change the import below if your package is not importable as `core`."""
import warnings
import numpy as np
import pytest

from Neuron.core import Tensor, operations as ops, shape as shp

rng = np.random.default_rng(0)


def rand(shape, lo=0.2, hi=0.8):
    return rng.uniform(lo, hi, size=shape)


def T(x, g=True):
    return Tensor(np.array(x, dtype=np.float64), needsGradient=g)


def gradcheck(fn, *arrays, eps=1e-6, tol=1e-5):
    """Compare autograd with central differences for every input."""
    arrays = [np.array(a, dtype=np.float64) for a in arrays]
    inputs = [T(a) for a in arrays]
    out = fn(*inputs)
    assert out.needsGradient, "output lost needsGradient"
    seed = np.asarray(rand(out.shape, 0.5, 1.5))
    out.backwardPropagation(seed)
    for i, a in enumerate(arrays):
        numeric = np.zeros_like(a)
        for idx in np.ndindex(a.shape):
            vals = []
            for sign in (1, -1):
                moved = [x.copy() for x in arrays]
                moved[i][idx] += sign * eps
                vals.append(np.sum(fn(*[T(x, False) for x in moved]).data * seed))
            numeric[idx] = (vals[0] - vals[1]) / (2 * eps)
        assert inputs[i].grad is not None, f"input {i} got no gradient"
        assert inputs[i].grad.shape == a.shape
        np.testing.assert_allclose(inputs[i].grad, numeric, rtol=tol, atol=tol)


# ---------------- construction and basic methods ----------------
@pytest.mark.parametrize("data", [1, 1.5, True, [], [[1, 2], [3, 4]], np.zeros((2, 0, 3))])
def test_construct(data):
    t = Tensor(data)
    assert t.shape == np.array(data).shape and t.dtype == np.array(data).dtype
    assert t.ndim == np.array(data).ndim and t.size == np.array(data).size
    assert t.grad is None and t.is_leaf

def test_constructor_copies():
    a = np.ones(2); t = Tensor(a); a[0] = 9
    assert t.data[0] == 1

@pytest.mark.parametrize("flag", [1, 0, "yes", None])
def test_bad_flag(flag):
    with pytest.raises(TypeError):
        Tensor([1.0], needsGradient=flag)

@pytest.mark.parametrize("data", [[1], [True]])
def test_non_float_cannot_require_grad(data):
    with pytest.raises(TypeError):
        Tensor(data, needsGradient=True)

def test_conversions_and_copies():
    t = T([1.0, 2.0])
    assert t.tolist() == [1.0, 2.0] and T(3.0).item() == 3.0
    n = t.numpy(); n[0] = 9
    d = t.detach(); d.fill(9)
    c = t.copy(); c.fill(9)
    assert t.data[0] == 1 and not d.needsGradient and c.needsGradient
    assert not t.astype(np.int64).needsGradient
    assert t.astype(np.float32).needsGradient
    assert "needsGradient=True" in repr(t) and str(t)

def test_len_iter_bool_hash():
    t = T([[1, 2], [3, 4]])
    assert len(t) == 2 and [r.shape for r in t] == [(2,), (2,)]
    assert bool(T([1.0])) and not bool(T(0.0))
    with pytest.raises(ValueError):
        bool(t)
    with pytest.raises(TypeError):
        len(T(1.0))
    assert len({t, t}) == 1

def test_numpy_interop():
    t = T([1.0, 2.0])
    np.testing.assert_array_equal(np.asarray(t.detach()), [1, 2])
    for convert in (np.asarray, lambda x: np.dot(x, x), lambda x: np.concatenate([x, x])):
        with pytest.raises(TypeError):
            convert(t)
    assert isinstance(np.array([1.0, 1.0]) + t, Tensor)
    with pytest.raises(TypeError):
        np.sin(t)

def test_fill_and_zero():
    t = Tensor([1.0, 2.0]); t.fill(5)
    assert t.tolist() == [5, 5]
    t.zero_(); assert t.tolist() == [0, 0]


# ---------------- differentiable ops ----------------
UNARY = {
    "neg": (ops.negative, .2, .8), "abs": (ops.absolute, -2, -.5),
    "reciprocal": (ops.reciprocal, .5, 2), "square": (ops.square, -2, 2),
    "sqrt": (ops.sqrt, .5, 2), "exp": (ops.exp, -2, 2), "log": (ops.log, .5, 2),
    "log2": (ops.log2, .5, 2), "log10": (ops.log10, .5, 2), "log1p": (ops.log1p, -.5, 2),
    "sin": (ops.sin, -3, 3), "cos": (ops.cos, -3, 3), "tan": (ops.tan, -1, 1),
    "arcsin": (ops.arcsin, -.8, .8), "arccos": (ops.arccos, -.8, .8),
    "arctan": (ops.arctan, -3, 3), "sinh": (ops.sinh, -2, 2), "cosh": (ops.cosh, -2, 2),
    "tanh": (ops.tanh, -2, 2), "arcsinh": (ops.arcsinh, -2, 2),
    "arccosh": (ops.arccosh, 1.5, 3), "arctanh": (ops.arctanh, -.8, .8),
    "clone": (ops.clone, -1, 1),
}

@pytest.mark.parametrize("name", UNARY)
@pytest.mark.parametrize("shape", [(), (3,), (2, 3), (2, 1, 2)])
def test_unary_grad(name, shape):
    fn, lo, hi = UNARY[name]
    gradcheck(fn, rand(shape, lo, hi))

BINARY = [ops.add, ops.subtract, ops.multiply, ops.divide, ops.power, ops.maximum, ops.minimum]
PAIRS = [((), ()), ((3,), ()), ((), (3,)), ((2, 3), (3,)), ((2, 1), (1, 3)),
         ((4, 1, 3), (2, 1)), ((1,), (2, 2))]

@pytest.mark.parametrize("fn", BINARY)
@pytest.mark.parametrize("sa,sb", PAIRS)
def test_binary_grad(fn, sa, sb):
    gradcheck(fn, rand(sa, .5, 2), rand(sb, .5, 2))

def test_operators_and_reflected():
    a = rand((3,), 1, 2)
    for fn in [lambda x: x + 2, lambda x: 2 + x, lambda x: x - 2, lambda x: 2 - x,
               lambda x: x * 2, lambda x: 2 * x, lambda x: x / 2, lambda x: 2 / x,
               lambda x: x ** 2, lambda x: 2 ** x, lambda x: -x, lambda x: abs(x)]:
        gradcheck(fn, a)

def test_same_tensor_twice():
    gradcheck(lambda x: x * x + x / x + x - x, rand((3,)))

@pytest.mark.parametrize("fn", [ops.add, ops.multiply])
def test_incompatible_shapes(fn):
    with pytest.raises(ValueError):
        fn(T(np.ones(2)), T(np.ones(3)))


# ---------------- reductions ----------------
REDUCTIONS = [ops.tensorSum, ops.mean, ops.product, ops.tensorMax, ops.tensorMin,
              ops.std, ops.variance, ops.norm]
AXES = [None, 0, 1, -1, (0, 1), (0, -1)]

@pytest.mark.parametrize("fn", REDUCTIONS)
@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("keep", [False, True])
def test_reduction_grad(fn, axis, keep):
    if fn is ops.norm and axis is None:
        pytest.skip("covered by test_norm_any_ndim")
    shape = (3, 4) if axis == (0, 1) or axis == (0, -1) else (2, 3, 4)
    gradcheck(lambda x: fn(x, axis=axis, keepdims=keep), rand(shape, .5, 2))

@pytest.mark.parametrize("shape", [(4,), (2, 3), (2, 3, 2), (2, 2, 2, 2)])
@pytest.mark.parametrize("keep", [False, True])
def test_norm_any_ndim(shape, keep):
    gradcheck(lambda x: ops.norm(x, keepdims=keep), rand(shape))

@pytest.mark.parametrize("fn", [ops.tensorSum, ops.mean, ops.product, ops.tensorMax,
                                ops.tensorMin, ops.variance])
def test_reduce_scalar(fn):
    x = T(3.0); fn(x).backwardPropagation()
    assert x.grad is not None and np.isfinite(x.grad)

@pytest.mark.parametrize("fn", [ops.tensorSum, ops.product])
def test_reduce_scalar_axis0(fn):
    x = T(3.0); fn(x, axis=0).backwardPropagation()
    assert x.grad == 1

@pytest.mark.parametrize("data,expected", [
    ([2, 0, 3], [0, 6, 0]), ([0, 0, 3], [0, 0, 0]), ([-2, 3, 4], [12, -8, -6])])
def test_product_zeros(data, expected):
    x = T(data); ops.product(x).backwardPropagation()
    np.testing.assert_allclose(x.grad, expected)

@pytest.mark.parametrize("fn", [ops.tensorMax, ops.tensorMin])
def test_reduction_ties_split(fn):
    x = T([1, 1]); fn(x).backwardPropagation()
    np.testing.assert_allclose(x.grad, [.5, .5])

@pytest.mark.parametrize("fn", [ops.maximum, ops.minimum])
def test_elementwise_ties_split(fn):
    a, b = T(1.0), T(1.0); fn(a, b).backwardPropagation()
    assert a.grad == .5 and b.grad == .5

def test_argmax_argmin():
    x = [[1, 5], [7, 0]]
    assert ops.argmax(T(x)) == 2 and ops.argmin(T(x)) == 3
    np.testing.assert_array_equal(np.asarray(ops.argmax(T(x), axis=1)), [1, 0])


# ---------------- matmul ----------------
@pytest.mark.parametrize("sa,sb", [
    ((3,), (3,)), ((2, 3), (3,)), ((3,), (3, 2)), ((2, 3), (3, 4)),
    ((5, 2, 3), (3, 4)), ((2, 3), (5, 3, 4)), ((5, 2, 3), (5, 3, 4)),
    ((2, 1, 2, 3), (4, 3, 2)), ((3,), (5, 3, 2)), ((5, 2, 3), (3,))])
def test_matmul_grad(sa, sb):
    gradcheck(ops.matmul, rand(sa), rand(sb))

def test_matmul_operator():
    gradcheck(lambda x: np.ones((2, 2)) @ x, rand((2, 3)))

def test_matmul_bad_shapes():
    with pytest.raises(ValueError):
        T(np.ones((2, 3))) @ T(np.ones((2, 3)))


# ---------------- indexing ----------------
@pytest.mark.parametrize("key", [
    0, -1, slice(1, None), (slice(None), 1), (1, 2), Ellipsis, None,
    np.array([0, 0, 1]), [1, 1], (np.array([0, 0]), np.array([1, 1])),
    np.array([True, False, True]), slice(0, 0)])
def test_getitem_grad(key):
    gradcheck(lambda x: x[key], rand((3, 4)))


# ---------------- autograd engine ----------------
def test_backward_requires_grad():
    with pytest.raises(RuntimeError):
        T(1.0, False).backwardPropagation()

def test_backward_non_scalar_needs_seed():
    with pytest.raises(RuntimeError):
        (T([1, 2]) * 2).backwardPropagation()

def test_backward_wrong_seed_shape():
    with pytest.raises(ValueError):
        (T([1, 2]) * 2).backwardPropagation(np.ones(3))

def test_grads_accumulate_and_reset():
    x = T(2.0); y = x * 3
    y.backwardPropagation(); y.backwardPropagation()
    assert x.grad == 6
    x.zero_grad(); assert x.grad is None

def test_leaf_backward_accumulates():
    x = T(2.0); x.backwardPropagation(); x.backwardPropagation()
    assert x.grad == 2

def test_diamond_graph():
    x = T(2.0); a = x * 3; (a * a + a).backwardPropagation()
    assert x.grad == 39

def test_deep_graph():
    x = T(1.0); y = x
    for _ in range(5000):
        y = y + 1
    y.backwardPropagation()
    assert x.grad == 1

def test_constants_get_no_grad():
    x, c = T(2.0), T(3.0, False)
    (x * c).backwardPropagation()
    assert c.grad is None and x.grad == 3

@pytest.mark.parametrize("mutate", ["fill", "zero_"])
def test_inplace_detected(mutate):
    x = T([1, 2]); y = x * x
    x.fill(3) if mutate == "fill" else x.zero_()
    with pytest.raises(RuntimeError):
        y.backwardPropagation(np.ones(2))

def test_inplace_through_numpy_view_detected():
    x = T([1, 2]); y = x * x
    with pytest.raises(ValueError):
        x.data[0] = 100
    y.backwardPropagation(np.ones(2))
    np.testing.assert_allclose(x.grad, [2, 4])

def test_index_mutated_after_forward():
    x = T([1, 2, 3]); idx = np.array([0]); y = x[idx]
    idx[0] = 2
    y.backwardPropagation(np.ones(1))
    np.testing.assert_allclose(x.grad, [1, 0, 0])

def test_grad_setter():
    x = T([1, 2])
    with pytest.raises(ValueError):
        x.grad = np.ones(3)
    with pytest.raises(ValueError):
        T(1.0, False).grad = 1.0
    g = np.ones(2); x.grad = g; g[0] = 9
    assert x.grad[0] == 1


# ---------------- dtypes and numerical edges ----------------
@pytest.mark.parametrize("fn", [lambda x: x + 1.0, lambda x: x * 2.0, lambda x: 1.0 / x])
def test_float32_with_python_scalar_stays_float32(fn):
    x = Tensor(np.ones(2, np.float32), needsGradient=True)
    y = fn(x)
    assert y.dtype == np.float32
    y.backwardPropagation(np.ones(2))
    assert x.grad.dtype == np.float32

def test_abs_at_zero_has_zero_grad():
    x = T([0, -1]); abs(x).backwardPropagation(np.ones(2))
    np.testing.assert_allclose(x.grad, [0, -1])

def test_zero_pow_zero_grad():
    x = T(0.0); (x ** 0).backwardPropagation()
    assert x.grad == 0

def test_negative_base_constant_exponent():
    gradcheck(lambda x: x ** 3, [-2.0, -1.0])

def test_power_allows_nonpositive_base_in_forward():
    assert (T([-2.0]) ** T([2.0])).data[0] == 4

@pytest.mark.parametrize("fn", [ops.std, ops.norm])
def test_constant_input_zero_grad(fn):
    x = T([0, 0]); fn(x).backwardPropagation()
    np.testing.assert_allclose(x.grad, [0, 0])

def test_tanh_large_input_no_warning():
    x = T(1000.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ops.tanh(x).backwardPropagation()
    assert x.grad == 0


# ---------------- comparisons and non-differentiable ----------------
@pytest.mark.parametrize("fn,np_fn", [
    (ops.equal, np.equal), (ops.not_equal, np.not_equal), (ops.less, np.less),
    (ops.less_equal, np.less_equal), (ops.greater, np.greater),
    (ops.greater_equal, np.greater_equal), (ops.modulo, np.mod)])
def test_binary_forward(fn, np_fn):
    a, b = np.array([1.0, 2, 3]), np.array([2.0])
    np.testing.assert_array_equal(fn(T(a), T(b)).data, np_fn(a, b))

@pytest.mark.parametrize("fn,np_fn", [
    (ops.ceil, np.ceil), (ops.floor, np.floor), (ops.sign, np.sign),
    (ops.tensorRound, np.round)])
def test_step_functions(fn, np_fn):
    a = np.array([-1.5, -.2, 0, .5, 2.7])
    np.testing.assert_array_equal(fn(T(a)).data, np_fn(a))


# ---------------- ops with no gradient yet ----------------
# Forward is always checked. The gradient check switches on by itself
# as soon as the op returns a tensor with needsGradient=True.
M = rand((3, 3)) + 3 * np.eye(3)
TODO = {
    "dot": (lambda x: ops.dot(x, x), lambda a: np.dot(a, a)),
    "transpose": (ops.transpose, np.transpose),
    "permute": (lambda x: ops.permute(x, (1, 0)), np.transpose),
    "inverse": (ops.inverse, np.linalg.inv),
    "determinant": (ops.determinant, np.linalg.det),
    "diagonal": (ops.diagonal, lambda a: np.diagonal(a, axis1=-2, axis2=-1)),
    "trace": (ops.trace, np.trace),
    "outer": (lambda x: ops.outer(x, x), lambda a: np.outer(a, a)),
    "einsum": (lambda x: ops.einsum("ij,jk->ik", x, x), lambda a: a @ a),
    "reshape": (lambda x: ops.reshape(x, (9,)), lambda a: a.reshape(9)),
    "flatten": (ops.flatten, np.ravel),
    "squeeze": (lambda x: ops.squeeze(x[None]), lambda a: a),
    "expand_dims": (lambda x: ops.expandDims(x, 0), lambda a: a[None]),
    "concatenate": (lambda x: ops.concatenate([x, x], axis=0), lambda a: np.concatenate([a, a])),
    "stack": (lambda x: ops.stack([x, x]), lambda a: np.stack([a, a])),
    "split": (lambda x: ops.split(x, 3)[1], lambda a: a[1:2]),
    "repeat": (lambda x: ops.repeat(x, 2, axis=0), lambda a: np.repeat(a, 2, axis=0)),
    "tile": (lambda x: ops.tile(x, 2), lambda a: np.tile(a, 2)),
    "broadcast_to": (lambda x: ops.broadcast_to(x, (2, 3, 3)), lambda a: np.broadcast_to(a, (2, 3, 3))),
    "broadcast_tensors": (lambda x: ops.broadcast_tensors([x, T(np.ones((2, 1, 1)), False)])[0],
                          lambda a: np.broadcast_to(a, (2, 3, 3))),
    "clip": (lambda x: ops.clip(x, 0, 2), lambda a: np.clip(a, 0, 2)),
}

@pytest.mark.parametrize("name", TODO)
def test_todo_forward(name):
    fn, np_fn = TODO[name]
    np.testing.assert_allclose(fn(T(M)).data, np_fn(M))

@pytest.mark.parametrize("name", TODO)
def test_todo_grad(name):
    fn, _ = TODO[name]
    if not fn(T(M)).needsGradient:
        pytest.skip("gradient not implemented yet")
    gradcheck(fn, M)


# ---------------- shape.py ----------------
def test_validate_shape():
    assert shp.validateShape([2, 0]) == (2, 0)
    assert shp.validateShape((np.int64(2),)) == (2,)

@pytest.mark.parametrize("bad,err", [
    (5, TypeError), ((1.5,), TypeError), ((True,), TypeError), ((-1,), ValueError)])
def test_validate_shape_bad(bad, err):
    with pytest.raises(err):
        shp.validateShape(bad)

def test_check_shapes_equal():
    assert shp.checkShapesEqual([1, 2], (1, 2)) and not shp.checkShapesEqual((1,), (1, 1))

@pytest.mark.parametrize("a", [(), (1,), (0,), (3,), (2, 1), (1, 3), (2, 3), (4, 1, 3)])
@pytest.mark.parametrize("b", [(), (1,), (0,), (3,), (2, 1), (1, 3), (2, 3)])
def test_broadcast_matches_numpy(a, b):
    try:
        expected = np.broadcast_shapes(a, b)
    except ValueError:
        assert not shp.canBroadcastShape(a, b)
        with pytest.raises(ValueError):
            shp.broadcast_shapes(a, b)
        return
    assert shp.canBroadcastShape(a, b) and shp.broadcast_shapes(a, b) == expected

@pytest.mark.parametrize("src,target", [
    ((2, 3), (2, 3)), ((2, 3), (3,)), ((2, 3), (1, 3)), ((2, 3), ()),
    ((4, 2, 3), (2, 1)), ((0,), (1,))])
def test_sum_shape(src, target):
    assert shp.sumShape(np.ones(src), target).shape == target
    assert shp.sumShape(np.ones(src), target).sum() == np.prod(src)

@pytest.mark.parametrize("src,target", [((3,), (1, 3)), ((2, 3), (2,))])
def test_sum_shape_bad(src, target):
    with pytest.raises(ValueError):
        shp.sumShape(np.ones(src), target)


# ---------------- extra cases ----------------
@pytest.mark.parametrize("eq,shapes", [
    ("ij,jk->ik", [(2, 3), (3, 4)]), ("ij,jk", [(2, 3), (3, 4)]), ("ii->", [(3, 3)]),
    ("ii->i", [(3, 3)]), ("ij->", [(2, 3)]), ("ij->i", [(2, 3)]), (",ij->ij", [(), (2, 3)]),
    ("...ij,jk->...ik", [(5, 2, 3), (3, 4)]), ("...i,...i->...", [(2, 1, 3), (4, 3)]),
    ("ij,ij->j", [(1, 3), (2, 3)]), ("i,j,k->ik", [(2,), (3,), (4,)]), ("iij->j", [(2, 2, 3)])])
def test_einsum_grad(eq, shapes):
    gradcheck(lambda *x: ops.einsum(eq, *x), *[rand(s) for s in shapes])

@pytest.mark.parametrize("sa,sb", [((), (3,)), ((3,), (3,)), ((2, 3), (3, 2)),
                                   ((2, 3), (4, 3, 2)), ((2, 2, 3), (4, 3, 2))])
def test_dot_grad(sa, sb):
    a, b = rand(sa), rand(sb)
    np.testing.assert_allclose(ops.dot(T(a), T(b)).data, np.dot(a, b))
    gradcheck(ops.dot, a, b)

@pytest.mark.parametrize("fn", [ops.determinant, ops.inverse])
def test_batched_linalg(fn):
    gradcheck(fn, rand((2, 3, 3)) + 3 * np.eye(3))

def test_determinant_singular():
    x = T([[1, 2], [2, 4]]); ops.determinant(x).backwardPropagation()
    np.testing.assert_allclose(x.grad, [[4, -2], [-2, 1]], atol=1e-12)

@pytest.mark.parametrize("arg,axis", [(3, 0), ([1, 4], -1), ([4, 1], 1)])
def test_split_grad(arg, axis):
    gradcheck(lambda x: ops.concatenate(ops.split(x, arg, axis), axis=axis), rand((6, 6)))

def test_modulo_grad():
    gradcheck(ops.modulo, [5.5, -7.2], [2.0, 3.0])

def test_concatenate_axis_none_and_default():
    assert ops.concatenate([T(np.ones((2, 2)))] * 2).shape == (4, 2)
    gradcheck(lambda x: ops.concatenate([x, x], axis=None), rand((2, 2)))

@pytest.mark.parametrize("fn", [lambda x: x.sum(), lambda x: np.sum(x), lambda x: np.mean(x, axis=0),
    lambda x: np.max(x), lambda x: x.min(1), lambda x: x.prod(), lambda x: x.T,
    lambda x: x.reshape(3, 2), lambda x: np.reshape(x, (6,)), lambda x: np.transpose(x),
    lambda x: x.flatten(), lambda x: x.squeeze()])
def test_methods(fn):
    gradcheck(fn, rand((2, 3)))

def test_data_is_protected():
    x = T([1, 2]); y = x * x
    with pytest.raises(ValueError):
        x.data[0] = 5
    x.data = x.data - 1
    with pytest.raises(RuntimeError):
        y.backwardPropagation(np.ones(2))

def test_graph_freed_without_gc():
    import gc, weakref
    gc.disable()
    try:
        r = weakref.ref(ops.exp(T(1.0)))
        assert r() is None
    finally:
        gc.enable()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_astype_keeps_graph(dtype):
    x = T([1, 2]); x.astype(dtype).sum().backwardPropagation()
    np.testing.assert_allclose(x.grad, [1, 1])
    assert x.grad.dtype == np.float64

def test_grad_dtype_follows_data():
    x = Tensor(np.ones(2, np.float32), needsGradient=True)
    x.sum().backwardPropagation()
    x.data = np.ones(2, np.float64)
    assert x.grad.dtype == np.float64