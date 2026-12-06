from sympy import sqrt, tan, I, symbols, Pow, S
from sympy.core.power import Pow as PowClass
from sympy.functions.elementary.trigonometric import tan as tan_func
from sympy.core.numbers import ImaginaryUnit
import sys

def test_sqrt_1_over_tan_complex():
    """Test that sqrt(1/tan(1+I)) does not cause RecursionError."""
    # This is the exact expression from the issue
    result = sqrt(1 / tan(1 + I))
    expected = 1 / sqrt(tan(1 + I))
    assert result == expected, f"Expected {expected}, got {result}"

def test_sqrt_1_over_tan_different_complex():
    """Test with a different complex argument to ensure the fix is general."""
    result = sqrt(1 / tan(2 - 3*I))
    expected = 1 / sqrt(tan(2 - 3*I))
    assert result == expected, f"Expected {expected}, got {result}"

def test_sqrt_1_over_complex_denominator():
    """Test sqrt(1/(3+4I)) which should work without recursion."""
    result = sqrt(1 / (3 + 4*I))
    # Expected: sqrt(3+4I)/5
    expected = sqrt(3 + 4*I) / 5
    assert result == expected, f"Expected {expected}, got {result}"

def test_sqrt_1_over_symbolic_complex():
    """Test sqrt(1/(a+b*I)) with symbolic real numbers."""
    a, b = symbols('a b', real=True)
    result = sqrt(1 / (a + b*I))
    # Expected: sqrt(a+b*I)/sqrt(a**2+b**2)
    expected = sqrt(a + b*I) / sqrt(a**2 + b**2)
    assert result == expected, f"Expected {expected}, got {result}"

def test_sqrt_1_over_tan_symbolic_real():
    """Test sqrt(1/tan(x)) with symbolic real variable."""
    x = symbols('x', real=True)
    result = sqrt(1 / tan(x))
    expected = 1 / sqrt(tan(x))
    assert result == expected, f"Expected {expected}, got {result}"

def test_sqrt_1_over_tan_pure_imaginary():
    """Test sqrt(1/tan(I)) with purely imaginary argument."""
    result = sqrt(1 / tan(I))
    expected = 1 / sqrt(tan(I))
    assert result == expected, f"Expected {expected}, got {result}"

def test_sqrt_1_over_tan_plus_one():
    """Test sqrt(1/(tan(1+I)+1)) with a sum in denominator."""
    result = sqrt(1 / (tan(1 + I) + 1))
    expected = 1 / sqrt(tan(1 + I) + 1)
    assert result == expected, f"Expected {expected}, got {result}"