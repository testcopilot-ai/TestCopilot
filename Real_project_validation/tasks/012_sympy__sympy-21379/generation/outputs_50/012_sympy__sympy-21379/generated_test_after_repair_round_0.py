from sympy import symbols, exp, sinh, cosh, tanh, Piecewise
from sympy.core.cache import clear_cache
from sympy.testing.pytest import raises
from sympy.polys.polyerrors import PolynomialError

def test_issue_21373():
    # Scenario 1: Original failing case with real symbols and sinh
    clear_cache()
    x_r, y_r = symbols('x_r y_r', real=True)
    z = symbols('z')
    expr = exp(sinh(Piecewise((x_r, y_r > x_r), (y_r, True)) / z))
    # This should not raise PolynomialError
    result = expr.subs({1: 1.0})
    assert result is not None

    # Scenario 2: With cosh instead of sinh
    clear_cache()
    x_r, y_r = symbols('x_r y_r', real=True)
    z = symbols('z')
    expr = exp(cosh(Piecewise((x_r, y_r > x_r), (y_r, True)) / z))
    result = expr.subs({1: 1.0})
    assert result is not None

    # Scenario 3: With tanh instead of sinh
    clear_cache()
    x_r, y_r = symbols('x_r y_r', real=True)
    z = symbols('z')
    expr = exp(tanh(Piecewise((x_r, y_r > x_r), (y_r, True)) / z))
    result = expr.subs({1: 1.0})
    assert result is not None

    # Scenario 4: With all plain (non-real) symbols
    clear_cache()
    x, y, z = symbols('x y z')
    expr = exp(sinh(Piecewise((x, y > x), (y, True)) / z))
    result = expr.subs({1: 1.0})
    assert result is not None

    # Scenario 5: Without division by z
    clear_cache()
    x_r, y_r = symbols('x_r y_r', real=True)
    expr = exp(sinh(Piecewise((x_r, y_r > x_r), (y_r, True))))
    result = expr.subs({1: 1.0})
    assert result is not None

    # Scenario 6: Without outer exp
    clear_cache()
    x_r, y_r = symbols('x_r y_r', real=True)
    z = symbols('z')
    expr = sinh(Piecewise((x_r, y_r > x_r), (y_r, True)) / z)
    result = expr.subs({1: 1.0})
    assert result is not None

    # Scenario 7: Second call without clearing cache should succeed
    clear_cache()
    x_r, y_r = symbols('x_r y_r', real=True)
    z = symbols('z')
    expr = exp(sinh(Piecewise((x_r, y_r > x_r), (y_r, True)) / z))
    # First call may fail on buggy version, but we test that second call works
    try:
        expr.subs({1: 1.0})
    except PolynomialError:
        pass
    # Second call should succeed
    result = expr.subs({1: 1.0})
    assert result is not None