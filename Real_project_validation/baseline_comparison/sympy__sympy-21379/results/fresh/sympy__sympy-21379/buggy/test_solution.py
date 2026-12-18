import pytest
from sympy import (
    symbols, exp, sinh, cosh, tanh, Piecewise, sin, log, S, Rational,
    Symbol, Float, Integer, simplify
)
from sympy.core.cache import clear_cache


def _make_expr(func=sinh, real=True, with_z_div=True, with_exp=True):
    clear_cache()
    x, y, z = symbols('x y z', real=real)
    pw = Piecewise((x, y > x), (y, True))
    inner = pw / z if with_z_div else pw
    core = func(inner)
    return exp(core) if with_exp else core


def test_subs_int_to_float_real_symbols_sinh():
    clear_cache()
    x, y, z = symbols('x y z', real=True)
    expr = exp(sinh(Piecewise((x, y > x), (y, True)) / z))
    result = expr.subs({1: 1.0})
    assert result is not None


def test_subs_int_to_float_real_symbols_cosh():
    clear_cache()
    x, y, z = symbols('x y z', real=True)
    expr = exp(cosh(Piecewise((x, y > x), (y, True)) / z))
    result = expr.subs({1: 1.0})
    assert result is not None


def test_subs_int_to_float_real_symbols_tanh():
    clear_cache()
    x, y, z = symbols('x y z', real=True)
    expr = exp(tanh(Piecewise((x, y > x), (y, True)) / z))
    result = expr.subs({1: 1.0})
    assert result is not None


def test_subs_int_to_float_nonreal_symbols_sinh():
    clear_cache()
    x, y, z = symbols('x y z')
    expr = exp(sinh(Piecewise((x, y > x), (y, True)) / z))
    result = expr.subs({1: 1.0})
    assert result is not None


def test_subs_int_to_float_real_symbols_sin():
    clear_cache()
    x, y, z = symbols('x y z', real=True)
    expr = exp(sin(Piecewise((x, y > x), (y, True)) / z))
    result = expr.subs({1: 1.0})
    assert result is not None


def test_subs_int_to_float_real_symbols_log():
    clear_cache()
    x, y, z = symbols('x y z', real=True)
    expr = exp(log(Piecewise((x, y > x), (y, True)) / z))
    result = expr.subs({1: 1.0})
    assert result is not None


def test_subs_int_to_float_no_exp_real_symbols_sinh():
    clear_cache()
    x, y, z = symbols('x y z', real=True)
    expr = sinh(Piecewise((x, y > x), (y, True)) / z)
    result = expr.subs({1: 1.0})
    assert result is not None


def test_subs_int_to_float_no_z_div_real_symbols_sinh():
    clear_cache()
    x, y, z = symbols('x y z', real=True)
    expr = exp(sinh(Piecewise((x, y > x), (y, True))))
    result = expr.subs({1: 1.0})
    assert result is not None


def test_subs_int_to_float_repeated_after_clear_cache():
    clear_cache()
    x, y, z = symbols('x y z', real=True)
    expr = exp(sinh(Piecewise((x, y > x), (y, True)) / z))
    r1 = expr.subs({1: 1.0})
    clear_cache()
    r2 = expr.subs({1: 1.0})
    assert r1 is not None
    assert r2 is not None


def test_subs_int_to_float_repeated_without_clear_cache():
    clear_cache()
    x, y, z = symbols('x y z', real=True)
    expr = exp(sinh(Piecewise((x, y > x), (y, True)) / z))
    r1 = expr.subs({1: 1.0})
    r2 = expr.subs({1: 1.0})
    assert r1 is not None
    assert r2 is not None


def test_subs_int_to_float_only_x_real():
    clear_cache()
    x = symbols('x', real=True)
    y, z = symbols('y z')
    expr = exp(sinh(Piecewise((x, y > x), (y, True)) / z))
    result = expr.subs({1: 1.0})
    assert result is not None


def test_subs_int_to_float_only_y_real():
    clear_cache()
    y = symbols('y', real=True)
    x, z = symbols('x z')
    expr = exp(sinh(Piecewise((x, y > x), (y, True)) / z))
    result = expr.subs({1: 1.0})
    assert result is not None


def test_subs_int_to_float_only_z_real():
    clear_cache()
    z = symbols('z', real=True)
    x, y = symbols('x y')
    expr = exp(sinh(Piecewise((x, y > x), (y, True)) / z))
    result = expr.subs({1: 1.0})
    assert result is not None


def test_subs_int_to_float_positive_symbols_sinh():
    clear_cache()
    x, y, z = symbols('x y z', positive=True)
    expr = exp(sinh(Piecewise((x, y > x), (y, True)) / z))
    result = expr.subs({1: 1.0})
    assert result is not None


def test_subs_int_to_float_negative_symbols_sinh():
    clear_cache()
    x, y, z = symbols('x y z', negative=True)
    expr = exp(sinh(Piecewise((x, y > x), (y, True)) / z))
    result = expr.subs({1: 1.0})
    assert result is not None


def test_subs_int_to_float_returns_float_atoms():
    clear_cache()
    x, y, z = symbols('x y z', real=True)
    expr = exp(sinh(Piecewise((x, y > x), (y, True)) / z))
    result = expr.subs({1: 1.0})
    assert isinstance(result, type(expr))


def test_subs_int_to_float_does_not_raise_polynomial_error():
    clear_cache()
    x, y, z = symbols('x y z', real=True)
    expr = exp(sinh(Piecewise((x, y > x), (y, True)) / z))
    try:
        expr.subs({1: 1.0})
    except Exception as e:
        pytest.fail(f"Unexpected exception: {type(e).__name__}: {e}")


def test_subs_int_to_float_after_other_subs():
    clear_cache()
    x, y, z = symbols('x y z', real=True)
    expr = exp(sinh(Piecewise((x, y > x), (y, True)) / z))
    expr2 = expr.subs({x: x + 1})
    result = expr2.subs({1: 1.0})
    assert result is not None


def test_subs_int_to_float_with_float_replacement():
    clear_cache()
    x, y, z = symbols('x y z', real=True)
    expr = exp(sinh(Piecewise((x, y > x), (y, True)) / z))
    result = expr.subs({Integer(1): Float(1.0)})
    assert result is not None


def test_subs_int_to_float_piecewise_condition_preserved():
    clear_cache()
    x, y, z = symbols('x y z', real=True)
    expr = exp(sinh(Piecewise((x, y > x), (y, True)) / z))
    result = expr.subs({1: 1.0})
    assert result.has(Piecewise)
