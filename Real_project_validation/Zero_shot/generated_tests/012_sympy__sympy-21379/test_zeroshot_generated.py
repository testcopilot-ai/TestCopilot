import pytest
from sympy import symbols, exp, sinh, Piecewise, cosh, tanh, sin, log
from sympy.core.cache import clear_cache

def test_subs_piecewise_hyperbolic_real_symbols():
    """Test that subs does not raise PolynomialError for hyperbolic functions with Piecewise and real symbols."""
    x, y, z = symbols('x y z', real=True)
    
    # Test with sinh
    clear_cache()
    expr = exp(sinh(Piecewise((x, y > x), (y, True)) / z))
    # This should not raise PolynomialError
    result = expr.subs({1: 1.0})
    assert result is not None
    
    # Test with cosh
    clear_cache()
    expr = exp(cosh(Piecewise((x, y > x), (y, True)) / z))
    result = expr.subs({1: 1.0})
    assert result is not None
    
    # Test with tanh
    clear_cache()
    expr = exp(tanh(Piecewise((x, y > x), (y, True)) / z))
    result = expr.subs({1: 1.0})
    assert result is not None

def test_subs_piecewise_other_functions():
    """Test that subs works with other functions and Piecewise with real symbols."""
    x, y, z = symbols('x y z', real=True)
    
    # Test with sin
    clear_cache()
    expr = exp(sin(Piecewise((x, y > x), (y, True)) / z))
    result = expr.subs({1: 1.0})
    assert result is not None
    
    # Test with log
    clear_cache()
    expr = exp(log(Piecewise((x, y > x), (y, True)) / z))
    result = expr.subs({1: 1.0})
    assert result is not None

def test_subs_piecewise_no_division():
    """Test that subs works without division by z."""
    x, y = symbols('x y', real=True)
    
    clear_cache()
    expr = exp(sinh(Piecewise((x, y > x), (y, True))))
    result = expr.subs({1: 1.0})
    assert result is not None

def test_subs_piecewise_no_exp():
    """Test that subs works without exp wrapper."""
    x, y, z = symbols('x y z', real=True)
    
    clear_cache()
    expr = sinh(Piecewise((x, y > x), (y, True)) / z)
    result = expr.subs({1: 1.0})
    assert result is not None

def test_subs_piecewise_nonreal_symbols():
    """Test that subs works with non-real symbols (original working case)."""
    x, y, z = symbols('x y z')
    
    clear_cache()
    expr = exp(sinh(Piecewise((x, y > x), (y, True)) / z))
    result = expr.subs({1: 1.0})
    assert result is not None

def test_subs_piecewise_mod_interaction():
    """Test that Mod with Piecewise and real symbols does not raise PolynomialError."""
    from sympy import Mod
    x_r, y_r = symbols('x_r y_r', real=True)
    z = symbols('z')
    
    clear_cache()
    # This should not raise PolynomialError
    result = Mod(Piecewise((x_r, y_r > x_r), (y_r, True)) / z, 1)
    assert result is not None

def test_subs_piecewise_is_zero():
    """Test that is_zero works with Piecewise and hyperbolic functions."""
    x_r, y_r = symbols('x_r y_r', real=True)
    z = symbols('z')
    
    clear_cache()
    # This should not raise PolynomialError
    result = sinh(Piecewise((x_r, y_r > x_r), (y_r, True)) * z ** -1.0).is_zero
    assert result is not None