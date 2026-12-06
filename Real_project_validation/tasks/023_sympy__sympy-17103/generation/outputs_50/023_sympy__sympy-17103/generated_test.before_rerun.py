import random
from sympy import symbols, MatrixSymbol, Matrix, eye, sin, exp, Function, Derivative, Trace, Abs
from sympy.functions import sqrt, cos, acos, asin, tan, atan, atan2, cosh, acosh, sinh, asinh, tanh, atanh, re, im, arg, erf, loggamma, log, ceiling, floor, sign
from sympy.matrices.expressions import Determinant, HadamardProduct, Inverse
from sympy.printing.tensorflow import TensorflowPrinter, tensorflow_code
from sympy.utilities.lambdify import lambdify
from sympy.external import import_module
from sympy.utilities.pytest import skip

tf = tensorflow = import_module("tensorflow")

x, y, z, t = symbols('x y z t')
M = MatrixSymbol("M", 3, 3)
N = MatrixSymbol("N", 3, 3)
P = MatrixSymbol("P", 3, 3)
Q = MatrixSymbol("Q", 3, 3)

def test_tensorflow_abs():
    if not tf:
        skip("TensorFlow not installed")
    expr = Abs(x)
    code = tensorflow_code(expr)
    assert code == "tensorflow.math.abs(x)", f"Expected tensorflow.math.abs(x), got {code}"

def test_tensorflow_sin():
    if not tf:
        skip("TensorFlow not installed")
    expr = sin(x)
    code = tensorflow_code(expr)
    assert code == "tensorflow.math.sin(x)", f"Expected tensorflow.math.sin(x), got {code}"

def test_tensorflow_matadd():
    if not tf:
        skip("TensorFlow not installed")
    expr = M + N
    code = tensorflow_code(expr)
    assert code == "tensorflow.math.add(M, N)", f"Expected tensorflow.math.add(M, N), got {code}"

def test_tensorflow_matmul():
    if not tf:
        skip("TensorFlow not installed")
    expr = M * N
    code = tensorflow_code(expr)
    assert code == "tensorflow.linalg.matmul(M, N)", f"Expected tensorflow.linalg.matmul(M, N), got {code}"

def test_tensorflow_trace():
    if not tf:
        skip("TensorFlow not installed")
    expr = Trace(M)
    code = tensorflow_code(expr)
    assert code == "tensorflow.linalg.trace(M)", f"Expected tensorflow.linalg.trace(M), got {code}"

def test_tensorflow_determinant():
    if not tf:
        skip("TensorFlow not installed")
    expr = Determinant(M)
    code = tensorflow_code(expr)
    assert code == "tensorflow.linalg.det(M)", f"Expected tensorflow.linalg.det(M), got {code}"

def test_tensorflow_inverse():
    if not tf:
        skip("TensorFlow not installed")
    expr = Inverse(M)
    code = tensorflow_code(expr)
    assert code == "tensorflow.linalg.inv(M)", f"Expected tensorflow.linalg.inv(M), got {code}"

def test_tensorflow_transpose():
    if not tf:
        skip("TensorFlow not installed")
    expr = M.T
    # Test for version >= 1.14
    code_v14 = tensorflow_code(expr, tensorflow_version='1.14')
    assert code_v14 == "tensorflow.linalg.matrix_transpose(M)", f"Expected tensorflow.linalg.matrix_transpose(M), got {code_v14}"
    # Test for older version
    code_v13 = tensorflow_code(expr, tensorflow_version='1.13')
    assert code_v13 == "tensorflow.matrix_transpose(M)", f"Expected tensorflow.matrix_transpose(M), got {code_v13}"