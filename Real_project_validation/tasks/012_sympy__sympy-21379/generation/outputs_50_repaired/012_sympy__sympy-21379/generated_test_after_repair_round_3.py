from sympy import symbols, exp, sinh, cosh, tanh, Piecewise
from sympy.core.cache import clear_cache

def test_issue_21379():
    # Scenario 1: Basic case with real symbols
    x, y, z = symbols('x y z', real=True)
    expr = exp(sinh(Piecewise((x, y > x), (y, True)) / z))
    # Should not raise PolynomialError
    result = expr.subs({1: 1.0})
    assert result == expr.subs({1: 1.0})

    # Scenario 2: After clearing cache
    clear_cache()
    x, y, z = symbols('x y z', real=True)
    expr = exp(sinh(Piecewise((x, y > x), (y, True)) / z))
    # Should not raise PolynomialError
    result = expr.subs({1: 1.0})
    assert result == expr.subs({1: 1.0})

    # Scenario 3: cosh instead of sinh
    x, y, z = symbols('x y z', real=True)
    expr = exp(cosh(Piecewise((x, y > x), (y, True)) / z))
    # Should not raise PolynomialError
    result = expr.subs({1: 1.0})
    assert result == expr.subs({1: 1.0})

    # Scenario 4: tanh instead of sinh
    x, y, z = symbols('x y z', real=True)
    expr = exp(tanh(Piecewise((x, y > x), (y, True)) / z))
    # Should not raise PolynomialError
    result = expr.subs({1: 1.0})
    assert result == expr.subs({1: 1.0})

    # Scenario 5: Without outer exp
    x, y, z = symbols('x y z', real=True)
    expr = sinh(Piecewise((x, y > x), (y, True)) / z)
    # Should not raise PolynomialError
    result = expr.subs({1: 1.0})
    assert result == expr.subs({1: 1.0})

    # Scenario 6: Without division by z
    x, y, z = symbols('x y z', real=True)
    expr = exp(sinh(Piecewise((x, y > x), (y, True))))
    # Should not raise PolynomialError
    result = expr.subs({1: 1.0})
    assert result == expr.subs({1: 1.0})

    # Scenario 7: z not real
    x, y = symbols('x y', real=True)
    z = symbols('z')
    expr = exp(sinh(Piecewise((x, y > x), (y, True)) / z))
    # Should not raise PolynomialError
    result = expr.subs({1: 1.0})
    assert result == expr.subs({1: 1.0})