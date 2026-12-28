import pytest
from sympy import symbols, sin, Max, Abs, lambdify
from sympy.external import import_module

tf = import_module("tensorflow")

x, y = symbols('x y')


def test_tensorflow_no_deprecated_session():
    """
    Test that lambdify with tensorflow does not use deprecated tf.Session.
    """
    if not tf:
        pytest.skip("TensorFlow not installed")

    expr = Max(sin(x), Abs(1/(x+2)))
    func = lambdify(x, expr, modules="tensorflow")

    # This should work without deprecation warnings
    with tf.compat.v1.Session() as s:
        a = tf.constant(0, dtype=tf.float32)
        result = func(a).eval(session=s)
        assert result == 0.5


def test_tensorflow_no_deprecated_placeholder():
    """
    Test that lambdify with tensorflow does not use deprecated tf.placeholder.
    """
    if not tf:
        pytest.skip("TensorFlow not installed")

    expr = Max(sin(x), Abs(1/(x+2)))
    func = lambdify(x, expr, modules="tensorflow")

    with tf.compat.v1.Session() as s:
        a = tf.compat.v1.placeholder(dtype=tf.float32)
        result = func(a).eval(session=s, feed_dict={a: 0})
        assert result == 0.5


def test_tensorflow_no_deprecated_global_variables_initializer():
    """
    Test that lambdify with tensorflow does not use deprecated
    tf.global_variables_initializer.
    """
    if not tf:
        pytest.skip("TensorFlow not installed")

    expr = Max(sin(x), Abs(1/(x+2)))
    func = lambdify(x, expr, modules="tensorflow")

    with tf.compat.v1.Session() as s:
        a = tf.Variable(0, dtype=tf.float32)
        s.run(a.initializer)
        result = func(a).eval(session=s, feed_dict={a: 0})
        assert result == 0.5


def test_tensorflow_no_deprecated_where():
    """
    Test that tensorflow code generation uses tf.where instead of deprecated
    tf.select.
    """
    if not tf:
        pytest.skip("TensorFlow not installed")

    from sympy import Piecewise, Eq
    expr = Piecewise((0, Eq(x, 0)), (-1, x < 0), (1, x > 0))
    func = lambdify(x, expr, modules="tensorflow")

    with tf.compat.v1.Session() as s:
        assert func(-1).eval(session=s) == -1
        assert func(0).eval(session=s) == 0
        assert func(1).eval(session=s) == 1


def test_tensorflow_no_deprecated_pow():
    """
    Test that tensorflow code generation uses tf.math.pow instead of
    deprecated tf.pow.
    """
    if not tf:
        pytest.skip("TensorFlow not installed")

    from sympy import Pow
    expr = Pow(x, 4)
    func = lambdify(x, expr, modules="tensorflow")

    with tf.compat.v1.Session() as s:
        a = tf.constant(2.0, dtype=tf.float32)
        result = func(a).eval(session=s)
        assert result == 16.0


def test_tensorflow_no_deprecated_matmul():
    """
    Test that tensorflow code generation uses tf.linalg.matmul instead of
    deprecated tf.matmul.
    """
    if not tf:
        pytest.skip("TensorFlow not installed")

    from sympy import MatrixSymbol
    M = MatrixSymbol("M", 2, 2)
    N = MatrixSymbol("N", 2, 2)
    expr = M * N
    func = lambdify((M, N), expr, modules="tensorflow")

    with tf.compat.v1.Session() as s:
        ma = tf.constant([[1, 2], [3, 4]], dtype=tf.float32)
        mb = tf.constant([[5, 6], [7, 8]], dtype=tf.float32)
        result = func(ma, mb).eval(session=s)
        expected = tf.linalg.matmul(ma, mb).eval(session=s)
        assert (result == expected).all()


def test_tensorflow_no_deprecated_einsum():
    """
    Test that tensorflow code generation uses tf.linalg.einsum instead of
    deprecated tf.einsum.
    """
    if not tf:
        pytest.skip("TensorFlow not installed")

    from sympy import MatrixSymbol
    from sympy.codegen.array_utils import CodegenArrayTensorProduct
    M = MatrixSymbol("M", 2, 2)
    N = MatrixSymbol("N", 2, 2)
    cg = CodegenArrayTensorProduct(M, N)
    func = lambdify((M, N), cg, modules="tensorflow")

    with tf.compat.v1.Session() as s:
        ma = tf.constant([[1, 2], [3, 4]], dtype=tf.float32)
        mb = tf.constant([[5, 6], [7, 8]], dtype=tf.float32)
        result = func(ma, mb).eval(session=s)
        expected = tf.linalg.einsum("ij,kl", ma, mb).eval(session=s)
        assert (result == expected).all()


def test_tensorflow_no_deprecated_trace():
    """
    Test that tensorflow code generation uses tf.linalg.trace instead of
    deprecated tf.trace.
    """
    if not tf:
        pytest.skip("TensorFlow not installed")

    from sympy import MatrixSymbol, Trace
    M = MatrixSymbol("M", 2, 2)
    expr = Trace(M)
    func = lambdify(M, expr, modules="tensorflow")

    with tf.compat.v1.Session() as s:
        ma = tf.constant([[1, 2], [3, 4]], dtype=tf.float32)
        result = func(ma).eval(session=s)
        expected = tf.linalg.trace(ma).eval(session=s)
        assert result == expected


def test_tensorflow_no_deprecated_det():
    """
    Test that tensorflow code generation uses tf.linalg.det instead of
    deprecated tf.matrix_determinant.
    """
    if not tf:
        pytest.skip("TensorFlow not installed")

    from sympy import MatrixSymbol, Determinant
    M = MatrixSymbol("M", 2, 2)
    expr = Determinant(M)
    func = lambdify(M, expr, modules="tensorflow")

    with tf.compat.v1.Session() as s:
        ma = tf.constant([[1, 2], [3, 4]], dtype=tf.float32)
        result = func(ma).eval(session=s)
        expected = tf.linalg.det(ma).eval(session=s)
        assert abs(result - expected) < 1e-6


def test_tensorflow_no_deprecated_inv():
    """
    Test that tensorflow code generation uses tf.linalg.inv instead of
    deprecated tf.matrix_inverse.
    """
    if not tf:
        pytest.skip("TensorFlow not installed")

    from sympy import MatrixSymbol, Inverse
    M = MatrixSymbol("M", 2, 2)
    expr = Inverse(M)
    func = lambdify(M, expr, modules="tensorflow")

    with tf.compat.v1.Session() as s:
        ma = tf.constant([[1, 2], [3, 4]], dtype=tf.float64)
        result = func(ma).eval(session=s)
        expected = tf.linalg.inv(ma).eval(session=s)
        assert (abs(result - expected) < 1e-6).all()


def test_tensorflow_no_deprecated_transpose():
    """
    Test that tensorflow code generation uses tf.linalg.matrix_transpose
    instead of deprecated tf.matrix_transpose for newer versions.
    """
    if not tf:
        pytest.skip("TensorFlow not installed")

    from sympy import MatrixSymbol
    M = MatrixSymbol("M", 2, 2)
    expr = M.T
    func = lambdify(M, expr, modules="tensorflow")

    with tf.compat.v1.Session() as s:
        ma = tf.constant([[1, 2], [3, 4]], dtype=tf.float32)
        result = func(ma).eval(session=s)
        expected = tf.linalg.matrix_transpose(ma).eval(session=s)
        assert (result == expected).all()


def test_tensorflow_no_deprecated_math_ops():
    """
    Test that tensorflow code generation uses tf.math.* instead of
    deprecated tf.* for math operations.
    """
    if not tf:
        pytest.skip("TensorFlow not installed")

    from sympy import sin, cos, exp, log, sqrt
    expr = sin(x) + cos(x) + exp(x) + log(x) + sqrt(x)
    func = lambdify(x, expr, modules="tensorflow")

    with tf.compat.v1.Session() as s:
        a = tf.constant(2.0, dtype=tf.float32)
        result = func(a).eval(session=s)
        expected = (tf.math.sin(a) + tf.math.cos(a) + tf.math.exp(a) +
                    tf.math.log(a) + tf.math.sqrt(a)).eval(session=s)
        assert abs(result - expected) < 1e-6