import random
from sympy import symbols, MatrixSymbol, sin, exp, sqrt, Abs, Eq, Trace, Inverse, Pow
from sympy.functions import sin as sin_func
from sympy.printing.tensorflow import tensorflow_code
from sympy.external import import_module
from sympy.utilities.pytest import skip

tf = import_module("tensorflow")

x, y, z, t = symbols('x y z t')
M = MatrixSymbol("M", 3, 3)

def test_tensorflow_code_abs():
    """Test that Abs maps to tensorflow.math.abs"""
    expr = Abs(x)
    result = tensorflow_code(expr)
    assert result == "tensorflow.math.abs(x)", f"Expected tensorflow.math.abs(x), got {result}"

def test_tensorflow_code_sin():
    """Test that sin maps to tensorflow.math.sin"""
    expr = sin(x)
    result = tensorflow_code(expr)
    assert result == "tensorflow.math.sin(x)", f"Expected tensorflow.math.sin(x), got {result}"

def test_tensorflow_code_eq():
    """Test that Eq maps to tensorflow.math.equal"""
    expr = Eq(x, y)
    result = tensorflow_code(expr)
    assert result == "tensorflow.math.equal(x, y)", f"Expected tensorflow.math.equal(x, y), got {result}"

def test_tensorflow_code_trace():
    """Test that Trace maps to tensorflow.linalg.trace"""
    expr = Trace(M)
    result = tensorflow_code(expr)
    assert result == "tensorflow.linalg.trace(M)", f"Expected tensorflow.linalg.trace(M), got {result}"

def test_tensorflow_code_transpose_version():
    """Test that Transpose uses version-dependent mapping"""
    expr = M.T
    result_v114 = tensorflow_code(expr, tensorflow_version='1.14')
    assert result_v114 == "tensorflow.linalg.matrix_transpose(M)", f"Expected tensorflow.linalg.matrix_transpose(M), got {result_v114}"
    result_v113 = tensorflow_code(expr, tensorflow_version='1.13')
    assert result_v113 == "tensorflow.matrix_transpose(M)", f"Expected tensorflow.matrix_transpose(M), got {result_v113}"

def test_tensorflow_code_inverse():
    """Test that Inverse maps to tensorflow.linalg.inv"""
    expr = Inverse(M)
    result = tensorflow_code(expr)
    assert result == "tensorflow.linalg.inv(M)", f"Expected tensorflow.linalg.inv(M), got {result}"

def test_tensorflow_code_sqrt():
    """Test that sqrt maps to tensorflow.math.sqrt"""
    expr = sqrt(x)
    result = tensorflow_code(expr)
    assert result == "tensorflow.math.sqrt(x)", f"Expected tensorflow.math.sqrt(x), got {result}"

def test_tensorflow_code_pow():
    """Test that Pow maps to tensorflow.math.pow"""
    expr = x**4
    result = tensorflow_code(expr)
    assert result == "tensorflow.math.pow(x, 4)", f"Expected tensorflow.math.pow(x, 4), got {result}"