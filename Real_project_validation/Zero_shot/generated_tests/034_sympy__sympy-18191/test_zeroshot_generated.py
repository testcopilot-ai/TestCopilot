import pytest
from sympy import sqrt, tan, I, Symbol

def test_sqrt_reciprocal_tan_complex():
    # This should not raise RecursionError
    result = sqrt(1 / tan(1 + I))
    expected = 1 / sqrt(tan(1 + I))
    assert result == expected

def test_sqrt_reciprocal_imaginary_symbolic():
    i = Symbol('i', imaginary=True)
    result = sqrt(3 / i)
    expected = 1 / sqrt(i) * sqrt(3)
    assert result == expected

def test_sqrt_reciprocal_imaginary_numeric():
    # Test with a purely imaginary number
    result = sqrt(1 / (3*I))
    expected = 1 / sqrt(3*I)
    assert result == expected

def test_sqrt_reciprocal_complex():
    # Test with a general complex number
    result = sqrt(1 / (2 + 3*I))
    expected = 1 / sqrt(2 + 3*I)
    assert result == expected