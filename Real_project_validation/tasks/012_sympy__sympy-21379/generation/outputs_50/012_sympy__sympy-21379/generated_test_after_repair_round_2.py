from sympy import symbols, exp, sinh, cosh, tanh, Piecewise
from sympy.testing.pytest import raises
from sympy.polys.polyerrors import PolynomialError

def test_issue_21373():
    # Scenario 1: Original failing case with real symbols and sinh
    x_r, y_r = symbols('x_r y_r', real=True)
    z = symbols('z')
    expr = exp(sinh(Piecewise((x_r, y_r > x_r), (y_r, True)) / z))
    # This should not raise PolynomialError
    expr.subs({1: 1.0})

    # Scenario 2: With cosh instead of sinh
    x_r, y_r = symbols('x_r y_r', real=True)
    z = symbols('z')
    expr = exp(cosh(Piecewise((x_r, y_r > x_r), (y_r, True)) / z))
    expr.subs({1: 1.0})

    # Scenario 3: With tanh instead of sinh
    x_r, y_r = symbols('x_r y_r', real=True)
    z = symbols('z')
    expr = exp(tanh(Piecewise((x_r, y_r > x_r), (y_r, True)) / z))
    expr.subs({1: 1.0})

    # Scenario 4: With all plain (non-real) symbols
    x, y, z = symbols('x y z')
    expr = exp(sinh(Piecewise((x, y > x), (y, True)) / z))
    expr.subs({1: 1.0})

    # Scenario 5: Without division by z
    x_r, y_r = symbols('x_r y_r', real=True)
    expr = exp(sinh(Piecewise((x_r, y_r > x_r), (y_r, True))))
    expr.subs({1: 1.0})

    # Scenario 6: Without outer exp
    x_r, y_r = symbols('x_r y_r', real=True)
    z = symbols('z')
    expr = sinh(Piecewise((x_r, y_r > x_r), (y_r, True)) / z)
    expr.subs({1: 1.0})

    # Scenario 7: Second call without clearing cache should succeed
    x_r, y_r = symbols('x_r y_r', real=True)
    z = symbols('z')
    expr = exp(sinh(Piecewise((x_r, y_r > x_r), (y_r, True)) / z))
    expr.subs({1: 1.0})
    expr.subs({1: 1.0})