import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from sympy import symbols, sin, cos, MatrixSymbol, Eq, Ne, Ge, Gt, Le, Lt, Piecewise, sqrt
from sympy.matrices.expressions import Inverse, Determinant, Trace, HadamardProduct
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

    expr = sin(x)
    code = tensorflow_code(expr)
    assert code == "tensorflow.math.sin(x)", f"Expected tensorflow.math.sin(x), got {code}"

    expr = cos(x)
    code = tensorflow_code(expr)
    assert code == "tensorflow.math.cos(x)", f"Expected tensorflow.math.cos(x), got {code}"

    expr = sqrt(x)
    code = tensorflow_code(expr)
    assert code == "tensorflow.math.sqrt(x)", f"Expected tensorflow.math.sqrt(x), got {code}"

    expr = x**2
    code = tensorflow_code(expr)
    assert code == "tensorflow.math.pow(x, 2)", f"Expected tensorflow.math.pow(x, 2), got {code}"


def test_tensorflow_matrix_operations():
    if not tf:
        skip("TensorFlow not installed")

    expr = M * N
    code = tensorflow_code(expr)
    assert code == "tensorflow.linalg.matmul(M, N)", f"Expected tensorflow.linalg.matmul(M, N), got {code}"

    expr = M.T
    code = tensorflow_code(expr, tensorflow_version='1.14')
    assert code == "tensorflow.linalg.matrix_transpose(M)", f"Expected tensorflow.linalg.matrix_transpose(M), got {code}"

    code = tensorflow_code(expr, tensorflow_version='1.13')
    assert code == "tensorflow.matrix_transpose(M)", f"Expected tensorflow.matrix_transpose(M), got {code}"

    expr = Inverse(M)
    code = tensorflow_code(expr)
    assert code == "tensorflow.linalg.inv(M)", f"Expected tensorflow.linalg.inv(M), got {code}"

    expr = Determinant(M)
    code = tensorflow_code(expr)
    assert code == "tensorflow.linalg.det(M)", f"Expected tensorflow.linalg.det(M), got {code}"

    expr = Trace(M)
    code = tensorflow_code(expr)
    assert code == "tensorflow.linalg.trace(M)", f"Expected tensorflow.linalg.trace(M), got {code}"

    expr = HadamardProduct(M, N)
    code = tensorflow_code(expr)
    assert code == "tensorflow.math.multiply(M, N)", f"Expected tensorflow.math.multiply(M, N), got {code}"


def test_tensorflow_relational():
    if not tf:
        skip("TensorFlow not installed")

    expr = Eq(x, y)
    code = tensorflow_code(expr)
    assert code == "tensorflow.math.equal(x, y)", f"Expected tensorflow.math.equal(x, y), got {code}"

    expr = Ne(x, y)
    code = tensorflow_code(expr)
    assert code == "tensorflow.math.not_equal(x, y)", f"Expected tensorflow.math.not_equal(x, y), got {code}"

    expr = Ge(x, y)
    code = tensorflow_code(expr)
    assert code == "tensorflow.math.greater_equal(x, y)", f"Expected tensorflow.math.greater_equal(x, y), got {code}"

    expr = Gt(x, y)
    code = tensorflow_code(expr)
    assert code == "tensorflow.math.greater(x, y)", f"Expected tensorflow.math.greater(x, y), got {code}"

    expr = Le(x, y)
    code = tensorflow_code(expr)
    assert code == "tensorflow.math.less_equal(x, y)", f"Expected tensorflow.math.less_equal(x, y), got {code}"

    expr = Lt(x, y)
    code = tensorflow_code(expr)
    assert code == "tensorflow.math.less(x, y)", f"Expected tensorflow.math.less(x, y), got {code}"


def test_tensorflow_piecewise():
    if not tf:
        skip("TensorFlow not installed")

    expr = Piecewise((x, x > 0), (0, True))
    code = tensorflow_code(expr)
    assert "tensorflow.where" in code or "tensorflow.select" in code, f"Expected tensorflow.where or tensorflow.select in code, got {code}"