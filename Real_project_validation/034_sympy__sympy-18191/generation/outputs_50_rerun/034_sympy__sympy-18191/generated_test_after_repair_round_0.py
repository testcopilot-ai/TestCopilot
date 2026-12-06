from sympy import sqrt, tan, I

def test_sqrt_1_over_tan_complex():
    """Test that sqrt(1/tan(1+I)) does not cause RecursionError."""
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
    expected = sqrt(3 + 4*I) / 5
    assert result == expected, f"Expected {expected}, got {result}"

def test_sqrt_1_over_tan_pure_imaginary():
    """Test sqrt(1/tan(I)) with purely imaginary argument."""
    result = sqrt(1 / tan(I))
    expected = 1 / sqrt(tan(I))
    assert result == expected, f"Expected {expected}, got {result}"