import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from sympy import symbols, sin, cos, MatrixSymbol, Eq, Ne, Ge, Gt, Le, Lt, Piecewise, Inverse, Determinant, Trace, HadamardProduct, sqrt
from sympy.printing.tensorflow import tensorflow_code
from sympy.external import import_module
from sympy.utilities.pytest import skip

tf = import_module("tensorflow")

x, y = symbols('x y')
M = MatrixSymbol("M", 3, 3)
N = MatrixSymbol("N", 3, 3)


def test_tensorflow_math_functions():
    if not tf:
        skip("TensorFlow not installed")

    # Test sin
    expr = sin(x)
    code = tensorflow_code(expr)
    assert code == "tensorflow.math.sin(x)", f"Expected tensorflow.math.sin(x), got {code}"

    # Test cos
    expr = cos(x)
    code = tensorflow_code(expr)
    assert code == "tensorflow.math.cos(x)", f"Expected tensorflow.math.cos(x), got {code}"

    # Test sqrt
    expr = sqrt(x)
    code = tensorflow_code(expr)
    assert code == "tensorflow.math.sqrt(x)", f"Expected tensorflow.math.sqrt(x), got {code}"

    # Test power
    expr = x**2
    code = tensorflow_code(expr)
    assert code == "tensorflow.math.pow(x, 2)", f"Expected tensorflow.math.pow(x, 2), got {code}"


def test_tensorflow_matrix_operations():
    if not tf:
        skip("TensorFlow not installed")

    # Test matrix multiplication
    expr = M * N
    code = tensorflow_code(expr)
    assert code == "tensorflow.linalg.matmul(M, N)", f"Expected tensorflow.linalg.matmul(M, N), got {code}"

    # Test matrix transpose
    expr = M.T
    code = tensorflow_code(expr, tensorflow_version='1.14')
    assert code == "tensorflow.linalg.matrix_transpose(M)", f"Expected tensorflow.linalg.matrix_transpose(M), got {code}"

    # Test matrix inverse
    expr = Inverse(M)
    code = tensorflow_code(expr)
    assert code == "tensorflow.linalg.inv(M)", f"Expected tensorflow.linalg.inv(M), got {code}"

    # Test matrix determinant
    expr = Determinant(M)
    code = tensorflow_code(expr)
    assert code == "tensorflow.linalg.det(M)", f"Expected tensorflow.linalg.det(M), got {code}"

    # Test trace
    expr = Trace(M)
    code = tensorflow_code(expr)
    assert code == "tensorflow.linalg.trace(M)", f"Expected tensorflow.linalg.trace(M), got {code}"

    # Test Hadamard product
    expr = HadamardProduct(M, N)
    code = tensorflow_code(expr)
    assert code == "tensorflow.math.multiply(M, N)", f"Expected tensorflow.math.multiply(M, N), got {code}"


def test_tensorflow_relational():
    if not tf:
        skip("TensorFlow not installed")

    # Test Eq
    expr = Eq(x, y)
    code = tensorflow_code(expr)
    assert code == "tensorflow.math.equal(x, y)", f"Expected tensorflow.math.equal(x, y), got {code}"

    # Test Ne
    expr = Ne(x, y)
    code = tensorflow_code(expr)
    assert code == "tensorflow.math.not_equal(x, y)", f"Expected tensorflow.math.not_equal(x, y), got {code}"

    # Test Ge
    expr = Ge(x, y)
    code = tensorflow_code(expr)
    assert code == "tensorflow.math.greater_equal(x, y)", f"Expected tensorflow.math.greater_equal(x, y), got {code}"

    # Test Gt
    expr = Gt(x, y)
    code = tensorflow_code(expr)
    assert code == "tensorflow.math.greater(x, y)", f"Expected tensorflow.math.greater(x, y), got {code}"

    # Test Le
    expr = Le(x, y)
    code = tensorflow_code(expr)
    assert code == "tensorflow.math.less_equal(x, y)", f"Expected tensorflow.math.less_equal(x, y), got {code}"

    # Test Lt
    expr = Lt(x, y)
    code = tensorflow_code(expr)
    assert code == "tensorflow.math.less(x, y)", f"Expected tensorflow.math.less(x, y), got {code}"


def test_tensorflow_piecewise():
    if not tf:
        skip("TensorFlow not installed")

    # Test Piecewise
    expr = Piecewise((x, x > 0), (0, True))
    code = tensorflow_code(expr)
    # The exact output depends on tensorflow version, but should contain 'tensorflow.where' or 'tensorflow.select'
    assert "tensorflow.where" in code or "tensorflow.select" in code, f"Expected tensorflow.where or tensorflow.select in code, got {code}"