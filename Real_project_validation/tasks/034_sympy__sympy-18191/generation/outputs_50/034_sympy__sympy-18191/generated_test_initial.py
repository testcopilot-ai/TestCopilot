from sympy import sqrt, tan, I, symbols
from sympy.core.cache import clear_cache

def test_issue_18190():
    # Scenario 1: sqrt(1 / tan(1 + I)) should not raise RecursionError
    result = sqrt(1 / tan(1 + I))
    expected = 1 / sqrt(tan(1 + I))
    assert result == expected, f"Expected {expected}, got {result}"

    # Scenario 2: sqrt(1 / tan(1 - I)) should not raise RecursionError
    result = sqrt(1 / tan(1 - I))
    expected = 1 / sqrt(tan(1 - I))
    assert result == expected, f"Expected {expected}, got {result}"

    # Scenario 3: sqrt(1 / tan(I)) should not raise RecursionError
    result = sqrt(1 / tan(I))
    expected = 1 / sqrt(tan(I))
    assert result == expected, f"Expected {expected}, got {result}"

    # Scenario 4: sqrt(1 / tan(2 + 3*I)) should not raise RecursionError
    result = sqrt(1 / tan(2 + 3*I))
    expected = 1 / sqrt(tan(2 + 3*I))
    assert result == expected, f"Expected {expected}, got {result}"

    # Scenario 5: sqrt(1 / tan(0.5 + 0.5*I)) should not raise RecursionError
    result = sqrt(1 / tan(0.5 + 0.5*I))
    expected = 1 / sqrt(tan(0.5 + 0.5*I))
    assert result == expected, f"Expected {expected}, got {result}"

    # Scenario 6: sqrt(1 / tan(z)) for symbolic complex z should not raise RecursionError
    z = symbols('z', complex=True)
    result = sqrt(1 / tan(z))
    expected = 1 / sqrt(tan(z))
    assert result == expected, f"Expected {expected}, got {result}"

    # Scenario 7: Numerical evaluation after simplification should work
    result = sqrt(1 / tan(1 + I)).evalf()
    expected = (1 / sqrt(tan(1 + I))).evalf()
    assert abs(result - expected) < 1e-10, f"Numerical mismatch: {result} vs {expected}"