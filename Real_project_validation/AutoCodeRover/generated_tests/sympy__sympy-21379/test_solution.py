import pytest
from sympy import symbols, exp, sinh, cosh, tanh, Piecewise, sin, log, clear_cache
from sympy.core.cache import clear_cache

def test_subs_with_real_symbols_and_sinh():
    clear_cache()
    x, y, z = symbols('x y z', real=True)
    expr = exp(sinh(Piecewise((x, y > x), (y, True)) / z))
    result = expr.subs({1: 1.0})
    assert result is not None

def test_subs_with_real_symbols_and_cosh():
    clear_cache()
    x, y, z = symbols('x y z', real=True)
    expr = exp(cosh(Piecewise((x, y > x), (y, True)) / z))
    result = expr.subs({1: 1.0})
    assert result is not None

def test_subs_with_real_symbols_and_tanh():
    clear_cache()
    x, y, z = symbols('x y z', real=True)
    expr = exp(tanh(Piecewise((x, y > x), (y, True)) / z))
    result = expr.subs({1: 1.0})
    assert result is not None

def test_subs_with_nonreal_symbols():
    clear_cache()
    x, y, z = symbols('x y z')
    expr = exp(sinh(Piecewise((x, y > x), (y, True)) / z))
    result = expr.subs({1: 1.0})
    assert result is not None

def test_subs_without_division():
    clear_cache()
    x, y, z = symbols('x y z', real=True)
    expr = exp(sinh(Piecewise((x, y > x), (y, True))))
    result = expr.subs({1: 1.0})
    assert result is not None

def test_subs_without_exp():
    clear_cache()
    x, y, z = symbols('x y z', real=True)
    expr = sinh(Piecewise((x, y > x), (y, True)) / z)
    result = expr.subs({1: 1.0})
    assert result is not None

def test_subs_with_sin():
    clear_cache()
    x, y, z = symbols('x y z', real=True)
    expr = exp(sin(Piecewise((x, y > x), (y, True)) / z))
    result = expr.subs({1: 1.0})
    assert result is not None

def test_subs_with_log():
    clear_cache()
    x, y, z = symbols('x y z', real=True)
    expr = exp(log(Piecewise((x, y > x), (y, True)) / z))
    result = expr.subs({1: 1.0})
    assert result is not None

def test_subs_twice_with_cache():
    clear_cache()
    x, y, z = symbols('x y z', real=True)
    expr = exp(sinh(Piecewise((x, y > x), (y, True)) / z))
    expr.subs({1: 1.0})
    result = expr.subs({1: 1.0})
    assert result is not None
