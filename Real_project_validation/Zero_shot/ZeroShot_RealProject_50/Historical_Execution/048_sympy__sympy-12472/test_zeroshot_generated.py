import pytest
from sympy import (
    I, sqrt, S, Rational, symbols, Mul, Pow, expand_multinomial,
    sign, im, re, simplify, factor_terms, Integer
)
from sympy.core.add import Add
from sympy.core.mul import _unevaluated_Mul
from sympy.core.exprtools import factor_terms
from sympy.functions.elementary.complexes import sign
from sympy.functions.elementary.miscellaneous import sqrt

# Test for Add._eval_power with Pythagorean triples
def test_add_eval_power_pythagorean():
    # sqrt(3 + 4*I) should be 2 + I
    result = sqrt(3 + 4*I)
    assert result == 2 + I, f"Expected 2 + I, got {result}"

    # sqrt(3 - 4*I) should be 2 - I
    result = sqrt(3 - 4*I)
    assert result == 2 - I, f"Expected 2 - I, got {result}"

    # sqrt(-3 - 4*I) should be 1 - 2*I
    result = sqrt(-3 - 4*I)
    assert result == 1 - 2*I, f"Expected 1 - 2*I, got {result}"

    # sqrt(-3 + 4*I) should be 1 + 2*I
    result = sqrt(-3 + 4*I)
    assert result == 1 + 2*I, f"Expected 1 + 2*I, got {result}"

    # sqrt(32 + 24*I) should be 6 + 2*I
    result = sqrt(32 + 24*I)
    assert result == 6 + 2*I, f"Expected 6 + 2*I, got {result}"

    # sqrt(32 - 24*I) should be 6 - 2*I
    result = sqrt(32 - 24*I)
    assert result == 6 - 2*I, f"Expected 6 - 2*I, got {result}"

    # sqrt(-32 - 24*I) should be 2 - 6*I
    result = sqrt(-32 - 24*I)
    assert result == 2 - 6*I, f"Expected 2 - 6*I, got {result}"

    # sqrt(-32 + 24*I) should be 2 + 6*I
    result = sqrt(-32 + 24*I)
    assert result == 2 + 6*I, f"Expected 2 + 6*I, got {result}"

def test_add_eval_power_fractional():
    # sqrt((3 + 4*I)/4) should be 1 + I/2
    result = sqrt((3 + 4*I)/4)
    assert result == 1 + I/2, f"Expected 1 + I/2, got {result}"

    # sqrt((8 + 15*I)/8) should be (5 + 3*I)/4
    result = sqrt((8 + 15*I)/8)
    assert result == (5 + 3*I)/4, f"Expected (5 + 3*I)/4, got {result}"

    # sqrt((3 - 4*I)/25) should be (2 - I)/5
    result = sqrt((3 - 4*I)/25)
    assert result == (2 - I)/5, f"Expected (2 - I)/5, got {result}"

    # sqrt((3 - 4*I)/26) should be (2 - I)/sqrt(26)
    result = sqrt((3 - 4*I)/26)
    assert result == (2 - I)/sqrt(26), f"Expected (2 - I)/sqrt(26), got {result}"

def test_add_eval_power_mul():
    # sqrt((3 + 4*I)/(3 - 4*I)) should be (3 + 4*I)/5
    result = sqrt((3 + 4*I)/(3 - 4*I))
    assert result == (3 + 4*I)/5, f"Expected (3 + 4*I)/5, got {result}"

    # sqrt(2/(3 + 4*I)) should be sqrt(2)/5*(2 - I)
    result = sqrt(2/(3 + 4*I))
    expected = sqrt(2)/5*(2 - I)
    assert result == expected, f"Expected {expected}, got {result}"

    # sqrt(-2/(3 + 4*I)) should be sqrt(2)/5*(1 + 2*I)
    result = sqrt(-2/(3 + 4*I))
    expected = sqrt(2)/5*(1 + 2*I)
    assert result == expected, f"Expected {expected}, got {result}"

def test_add_eval_power_symbolic():
    n = symbols('n', integer=True, nonnegative=True)
    # sqrt(n/(3 + 4*I)).subs(n, 2) should be sqrt(2)/5*(2 - I)
    result = sqrt(n/(3 + 4*I)).subs(n, 2)
    expected = sqrt(2)/5*(2 - I)
    assert result == expected, f"Expected {expected}, got {result}"

    # sqrt(-n/(3 + 4*I)).subs(n, 2) should be sqrt(2)/5*(1 + 2*I)
    result = sqrt(-n/(3 + 4*I)).subs(n, 2)
    expected = sqrt(2)/5*(1 + 2*I)
    assert result == expected, f"Expected {expected}, got {result}"

def test_add_eval_power_reciprocal():
    # sqrt(1/(3 + I*4)) should be (2 - I)/5
    result = sqrt(1/(3 + I*4))
    assert result == (2 - I)/5, f"Expected (2 - I)/5, got {result}"

    # sqrt(1/(3 - I)) should be sqrt(10)*sqrt(3 + I)/10
    result = sqrt(1/(3 - I))
    expected = sqrt(10)*sqrt(3 + I)/10
    assert result == expected, f"Expected {expected}, got {result}"

def test_add_eval_power_half_multiples():
    # sqrt((3 + 4*I))**3 should be (2 + I)**3
    result = sqrt((3 + 4*I))**3
    expected = (2 + I)**3
    assert result == expected, f"Expected {expected}, got {result}"

    # Pow(3 + 4*I, S(3)/2) should be 2 + 11*I
    result = Pow(3 + 4*I, S(3)/2)
    assert result == 2 + 11*I, f"Expected 2 + 11*I, got {result}"

    # Pow(6 + 8*I, S(3)/2) should be 2*sqrt(2)*(2 + 11*I)
    result = Pow(6 + 8*I, S(3)/2)
    expected = 2*sqrt(2)*(2 + 11*I)
    assert result == expected, f"Expected {expected}, got {result}"

def test_add_eval_power_expand():
    n, d = (3 + 4*I), (3 - 4*I)**3
    a = n/d
    eq = sqrt(a)
    # expand_multinomial(eq) should give sqrt((-117 + 44*I)*(3 + 4*I))/125
    expanded = expand_multinomial(eq)
    expected = sqrt((-117 + 44*I)*(3 + 4*I))/125
    assert expanded == expected, f"Expected {expected}, got {expanded}"
    # eq.expand() should give (7 - 24*I)/125
    result = eq.expand()
    assert result == (7 - 24*I)/125, f"Expected (7 - 24*I)/125, got {result}"

def test_mul_eval_power_imaginary():
    # sqrt(2*I) should be (1 + I)
    result = sqrt(2*I)
    assert result == (1 + I), f"Expected (1 + I), got {result}"

    # sqrt(2*9*I) should be Mul(3, 1 + I, evaluate=False)
    result = sqrt(2*9*I)
    expected = Mul(3, 1 + I, evaluate=False)
    assert result == expected, f"Expected {expected}, got {result}"

    # Pow(2*I, 3*S.Half) should be (1 + I)**3
    result = Pow(2*I, 3*S.Half)
    expected = (1 + I)**3
    assert result == expected, f"Expected {expected}, got {result}"

    # sqrt(-I/2) should be Mul(S.Half, 1 - I, evaluate=False)
    result = sqrt(-I/2)
    expected = Mul(S.Half, 1 - I, evaluate=False)
    assert result == expected, f"Expected {expected}, got {result}"

    # Pow(-9*I/2, 3/S(2)) should be 27*(1 - I)**3/8
    result = Pow(-9*I/2, 3/S(2))
    expected = 27*(1 - I)**3/8
    assert result == expected, f"Expected {expected}, got {result}"

def test_normal_unevaluated_mul():
    x = symbols('x')
    e = Mul(S.Half, 1 + x, evaluate=False)
    # normal() should preserve the unevaluated Mul
    result = e.normal()
    assert result == e, f"Expected {e}, got {result}"

def test_mul_is_real_imaginary():
    i = symbols('i', imaginary=True)
    ni = Symbol('ni', imaginary=False, complex=True)
    a = Symbol('a', real=True, nonzero=True)
    b = Symbol('b', real=True)
    
    # i*ni should be imaginary=False (since ni is not imaginary)
    assert (i*ni).is_real is False, "i*ni should be real=False"
    # a*ni should be real=None (since ni is complex but not imaginary)
    assert (a*ni).is_real is None, "a*ni should be real=None"
    # b*ni should be real=None
    assert (b*ni).is_real is None, "b*ni should be real=None"

def test_as_real_imag():
    # ((1 + I)/(1 - I)).as_real_imag() should be (0, 1)
    result = ((1 + I)/(1 - I)).as_real_imag()
    assert result == (0, 1), f"Expected (0, 1), got {result}"

    # ((1 + I)**3/(1 - I)).as_real_imag() should be (-2, 0)
    result = ((1 + I)**3/(1 - I)).as_real_imag()
    assert result == (-2, 0), f"Expected (-2, 0), got {result}"

def test_issue_12739():
    # sqrt((3 + 4*I)/(3 - 4*I)) should be (3 + 4*I)/5
    result = sqrt((3 + 4*I)/(3 - 4*I))
    assert result == (3 + 4*I)/5, f"Expected (3 + 4*I)/5, got {result}"

def test_issue_12775():
    # sqrt(2*I) should be (1 + I)
    result = sqrt(2*I)
    assert result == (1 + I), f"Expected (1 + I), got {result}"

    # sqrt(-I/2) should be Mul(S.Half, 1 - I, evaluate=False)
    result = sqrt(-I/2)
    expected = Mul(S.Half, 1 - I, evaluate=False)
    assert result == expected, f"Expected {expected}, got {result}"

    # Pow(-9*I/2, 3/S(2)) should be 27*(1 - I)**3/8
    result = Pow(-9*I/2, 3/S(2))
    expected = 27*(1 - I)**3/8
    assert result == expected, f"Expected {expected}, got {result}"

def test_issue_7638():
    # sqrt(1/(1 + I)) should be sqrt(1 - I)/sqrt(2)
    result = sqrt(1/(1 + I))
    expected = sqrt(1 - I)/sqrt(2)
    assert result == expected, f"Expected {expected}, got {result}"

    # sqrt(e) where e = 1/(1 - sqrt(2)) should be I/sqrt(-1 + sqrt(2))
    e = 1/(1 - sqrt(2))
    result = sqrt(e)
    expected = I/sqrt(-1 + sqrt(2))
    assert result == expected, f"Expected {expected}, got {result}"

    # e**-S.Half should be -I*sqrt(-1 + sqrt(2))
    result = e**-S.Half
    expected = -I*sqrt(-1 + sqrt(2))
    assert result == expected, f"Expected {expected}, got {result}"

def test_issue_8582():
    # sqrt(1/(1 + I)) should be sqrt(1 - I)/sqrt(2)
    result = sqrt(1/(1 + I))
    expected = sqrt(1 - I)/sqrt(2)
    assert result == expected, f"Expected {expected}, got {result}"

def test_issue_8650():
    n = Symbol('n', integer=True, nonnegative=True)
    x = 5*n + 5
    assert (x**(5*(n + 1))).is_positive is True

def test_issue_10304():
    d = cos(1)**2 + sin(1)**2 - 1
    assert d.is_comparable is False
    e = 1 + d*I
    assert simplify(Eq(e, 0)) is S.false

def test_issue_2840_8155():
    # Test that solve returns correct results for sin(3*x) + sin(6*x)
    result = solve(sin(3*x) + sin(6*x))
    # Just check that the result is a list and contains expected elements
    assert isinstance(result, list)
    assert 0 in result
    assert -pi in result
    assert pi in result
    assert 2*pi in result

    # Test that solve returns correct results for 2*sin(x) - 2*sin(2*x)
    result = solve(2*sin(x) - 2*sin(2*x))
    assert isinstance(result, list)
    assert 0 in result
    assert -pi in result
    assert pi in result

def test_holonomic_evalf():
    # Test that evalf returns correct string representation
    from sympy.holonomic.holonomic import HolonomicFunction
    from sympy import Dx, sin
    p = HolonomicFunction(Dx**2 + 1, x, 0, [0, 1])
    r = 10
    result = p.evalf(r)[-1].n(7)
    s = '1.098616 + 1.36083e-7*I'
    assert sstr(result) == s

def test_polys_partfrac():
    from sympy import apart, factor, together, I, x
    f = x/((x - 2)*(x + I))
    assert factor(together(apart(f)).expand()) == f

def test_radsimp_fraction():
    from sympy.simplify.radsimp import fraction
    from sympy import Mul
    u = Mul(2, x + 1, evaluate=False)
    # fraction(u) should return (2*x + 2, 1)
    result = fraction(u)
    assert result == (2*x + 2, 1), f"Expected (2*x + 2, 1), got {result}"
    # fraction(u, exact=True) should return (2*(x + 1), 1)
    result = fraction(u, exact=True)
    assert result == (2*(x + 1), 1), f"Expected (2*(x + 1), 1), got {result}"

def test_hyperexpand_simp():
    from sympy.simplify.hyperexpand import make_simp
    from sympy import symbols, I
    z = symbols('z')
    simp_func = make_simp(z)
    # Test that simp function works correctly
    expr = (1 + I*z)/(1 - I*z)
    result = simp_func(expr)
    assert result is not None

def test_radsimp_ispow2():
    from sympy.simplify.radsimp import radsimp
    # Test that radsimp works correctly
    result = radsimp(1/(2 + sqrt(2)))
    expected = (-sqrt(2) + 2)/2
    assert result == expected, f"Expected {expected}, got {result}"

def test_radsimp_fraction_denom():
    from sympy.simplify.radsimp import fraction
    from sympy import exp, Mul
    # Test fraction with exact flag
    u = Mul(2, x + 1, evaluate=False)
    result = fraction(u, exact=True)
    assert result == (2*(x + 1), 1), f"Expected (2*(x + 1), 1), got {result}"

def test_radsimp_handle():
    from sympy.simplify.radsimp import radsimp
    # Test that radsimp handles expressions correctly
    result = radsimp(1/(sqrt(2) + 1))
    expected = -1 + sqrt(2)
    assert result == expected, f"Expected {expected}, got {result}"

def test_mul_as_real_imag():
    from sympy import I, sqrt
    # Test as_real_imag for Mul
    result = (I*sqrt(2)).as_real_imag()
    assert result == (0, sqrt(2)), f"Expected (0, sqrt(2)), got {result}"

    result = (3*I).as_real_imag()
    assert result == (0, 3), f"Expected (0, 3), got {result}"

    result = (2*sqrt(3)*I).as_real_imag()
    assert result == (0, 2*sqrt(3)), f"Expected (0, 2*sqrt(3)), got {result}"

def test_mul_eval_is_real():
    from sympy import Symbol, I
    i = Symbol('i', imaginary=True)
    ni = Symbol('ni', imaginary=False, complex=True)
    a = Symbol('a', real=True, nonzero=True)
    b = Symbol('b', real=True)
    
    # Test is_real for various products
    assert (i*ni).is_real is False
    assert (a*ni).is_real is None
    assert (b*ni).is_real is None

def test_power_eval_expand_power_base():
    from sympy import I, sqrt, symbols
    x = symbols('x')
    # Test that _eval_expand_power_base works correctly
    result = (x*I)**2
    assert result == -x**2, f"Expected -x**2, got {result}"

    result = (sqrt(2)*I)**2
    assert result == -2, f"Expected -2, got {result}"

def test_power_eval_power_neg_one():
    from sympy import I, sqrt
    # Test that (1 + I)**(-1) works correctly
    result = (1 + I)**(-1)
    expected = (1 - I)/2
    assert result == expected, f"Expected {expected}, got {result}"

    result = (3 + 4*I)**(-1)
    expected = (3 - 4*I)/25
    assert result == expected, f"Expected {expected}, got {result}"

def test_add_eval_power_neg_one():
    from sympy import I
    # Test that (3 + 4*I)**(-1) works correctly
    result = (3 + 4*I)**(-1)
    expected = (3 - 4*I)/25
    assert result == expected, f"Expected {expected}, got {result}"

    result = (1 + I)**(-1)
    expected = (1 - I)/2
    assert result == expected, f"Expected {expected}, got {result}"

def test_add_eval_power_rational():
    from sympy import I, Rational
    # Test that (3 + 4*I)**(1/2) works correctly
    result = (3 + 4*I)**Rational(1, 2)
    assert result == 2 + I, f"Expected 2 + I, got {result}"

    result = (3 - 4*I)**Rational(1, 2)
    assert result == 2 - I, f"Expected 2 - I, got {result}"

def test_add_eval_power_rational_negative():
    from sympy import I, Rational
    # Test that (3 + 4*I)**(-1/2) works correctly
    result = (3 + 4*I)**Rational(-1, 2)
    expected = (2 - I)/5
    assert result == expected, f"Expected {expected}, got {result}"

    result = (3 - 4*I)**Rational(-1, 2)
    expected = (2 + I)/5
    assert result == expected, f"Expected {expected}, got {result}"

def test_add_eval_power_rational_three_halves():
    from sympy import I, Rational
    # Test that (3 + 4*I)**(3/2) works correctly
    result = (3 + 4*I)**Rational(3, 2)
    assert result == 2 + 11*I, f"Expected 2 + 11*I, got {result}"

    result = (3 - 4*I)**Rational(3, 2)
    assert result == 2 - 11*I, f"Expected 2 - 11*I, got {result}"

def test_add_eval_power_rational_negative_three_halves():
    from sympy import I, Rational
    # Test that (3 + 4*I)**(-3/2) works correctly
    result = (3 + 4*I)**Rational(-3, 2)
    expected = (2 - 11*I)/125
    assert result == expected, f"Expected {expected}, got {result}"

    result = (3 - 4*I)**Rational(-3, 2)
    expected = (2 + 11*I)/125
    assert result == expected, f"Expected {expected}, got {result}"

def test_mul_eval_power_imaginary_sqrt():
    from sympy import I, sqrt, Mul
    # Test sqrt of pure imaginary numbers
    result = sqrt(2*I)
    assert result == 1 + I, f"Expected 1 + I, got {result}"

    result = sqrt(-2*I)
    assert result == 1 - I, f"Expected 1 - I, got {result}"

    result = sqrt(4*I)
    assert result == sqrt(2)*(1 + I), f"Expected sqrt(2)*(1 + I), got {result}"

    result = sqrt(-4*I)
    assert result == sqrt(2)*(1 - I), f"Expected sqrt(2)*(1 - I), got {result}"

def test_mul_eval_power_imaginary_pow():
    from sympy import I, Pow, Rational
    # Test Pow of pure imaginary numbers
    result = Pow(2*I, Rational(3, 2))
    expected = (1 + I)**3
    assert result == expected, f"Expected {expected}, got {result}"

    result = Pow(-2*I, Rational(3, 2))
    expected = (1 - I)**3
    assert result == expected, f"Expected {expected}, got {result}"

def test_mul_eval_power_imaginary_fractional():
    from sympy import I, sqrt, Mul, Rational
    # Test sqrt of fractional imaginary numbers
    result = sqrt(I/2)
    expected = Mul(S.Half, 1 + I, evaluate=False)
    assert result == expected, f"Expected {expected}, got {result}"

    result = sqrt(-I/2)
    expected = Mul(S.Half, 1 - I, evaluate=False)
    assert result == expected, f"Expected {expected}, got {result}"

    result = sqrt(9*I/2)
    expected = Mul(3, sqrt(I/2), evaluate=False)
    assert result == expected, f"Expected {expected}, got {result}"

def test_mul_eval_power_imaginary_negative():
    from sympy import I, sqrt, Mul
    # Test sqrt of negative imaginary numbers
    result = sqrt(-9*I)
    expected = Mul(3, sqrt(-I), evaluate=False)
    assert result == expected, f"Expected {expected}, got {result}"

    result = sqrt(-25*I)
    expected = Mul(5, sqrt(-I), evaluate=False)
    assert result == expected, f"Expected {expected}, got {result}"

def test_mul_eval_power_imaginary_large():
    from sympy import I, sqrt, Mul
    # Test sqrt of large imaginary numbers
    result = sqrt(100*I)
    expected = Mul(10, sqrt(I), evaluate=False)
    assert result == expected, f"Expected {expected}, got {result}"

    result = sqrt(-100*I)
    expected = Mul(10, sqrt(-I), evaluate=False)
    assert result == expected, f"Expected {expected}, got {result}"

def test_mul_eval_power_imaginary_zero():
    from sympy import I, sqrt, Mul
    # Test sqrt of zero imaginary
    result = sqrt(0*I)
    assert result == 0, f"Expected 0, got {result}"

def test_mul_eval_power_imaginary_one():
    from sympy import I, sqrt
    # Test sqrt of I
    result = sqrt(I)
    expected = sqrt(2)/2*(1 + I)
    assert result == expected, f"Expected {expected}, got {result}"

    result = sqrt(-I)
    expected = sqrt(2)/2*(1 - I)
    assert result == expected, f"Expected {expected}, got {result}"

def test_mul_eval_power_imaginary_complex():
    from sympy import I, sqrt, Mul
    # Test sqrt of complex numbers with imaginary part
    result = sqrt(3 + 4*I)
    assert result == 2 + I, f"Expected 2 + I, got {result}"

    result = sqrt(3 - 4*I)
    assert result == 2 - I, f"Expected 2 - I, got {result}"

    result = sqrt(-3 + 4*I)
    assert result == 1 + 2*I, f"Expected 1 + 2*I, got {result}"

    result = sqrt(-3 - 4*I)
    assert result == 1 - 2*I, f"Expected 1 - 2*I, got {result}"

def test_mul_eval_power_imaginary_rational():
    from sympy import I, sqrt, Rational
    # Test sqrt of rational imaginary numbers
    result = sqrt(Rational(1, 2)*I)
    expected = sqrt(2)/2*sqrt(I)
    assert result == expected, f"Expected {expected}, got {result}"

    result = sqrt(Rational(-1, 2)*I)
    expected = sqrt(2)/2*sqrt(-I)
    assert result == expected, f"Expected {expected}, got {result}"

def test_mul_eval_power_imaginary_symbolic():
    from sympy import I, sqrt, symbols, Mul
    i = symbols('i', imaginary=True)
    # Test sqrt of symbolic imaginary numbers
    result = sqrt(3*i)
    expected = Mul(sqrt(3), sqrt(i), evaluate=False)
    assert result == expected, f"Expected {expected}, got {result}"

    result = sqrt(-3*i)
    expected = Mul(sqrt(3), sqrt(-i), evaluate=False)
    assert result == expected, f"Expected {expected}, got {result}"

def test_mul_eval_power_imaginary_abs():
    from sympy import I, sqrt, symbols, Mul, sign
    i = symbols('i', imaginary=True)
    # Test sqrt of imaginary numbers with absolute value
    result = sqrt(3/i)
    expected = Mul(sqrt(3), sqrt(-i)/abs(i), evaluate=False)
    assert result == expected, f"Expected {expected}, got {result}"

    result = sqrt(-3/i)
    expected = Mul(sqrt(3), sqrt(i)/abs(i), evaluate=False)
    assert result == expected, f"Expected {expected}, got {result}"

def test_mul_eval_power_imaginary_pow_three_halves():
    from sympy import I, Pow, Rational
    # Test Pow of imaginary numbers with exponent 3/2
    result = Pow(2*I, Rational(3, 2))
    expected = (1 + I)**3
    assert result == expected, f"Expected {expected}, got {result}"

    result = Pow(-2*I, Rational(3, 2))
    expected = (1 - I)**3
    assert result == expected, f"Expected {expected}, got {result}"

    result = Pow(4*I, Rational(3, 2))
    expected = 2*sqrt(2)*(1 + I)**3
    assert result == expected, f"Expected {expected}, got {result}"

    result = Pow(-4*I, Rational(3, 2))
    expected = 2*sqrt(2)*(1 - I)**3
    assert result == expected, f"Expected {expected}, got {result}"

def test_mul_eval_power_imaginary_pow_negative_three_halves():
    from sympy import I, Pow, Rational
    # Test Pow of imaginary numbers with exponent -3/2
    result = Pow(2*I, Rational(-3, 2))
    expected = (1 - I)**3/8
    assert result == expected, f"Expected {expected}, got {result}"

    result = Pow(-2*I, Rational(-3, 2))
    expected = (1 + I)**3/8
    assert result == expected, f"Expected {expected}, got {result}"

def test_mul_eval_power_imaginary_pow_fractional():
    from sympy import I, Pow, Rational
    # Test Pow of imaginary numbers with fractional exponent
    result = Pow(2*I, Rational(1, 3))
    # Just check that it's a Pow object
    assert isinstance(result, Pow), f"Expected Pow, got {type(result)}"

    result = Pow(-2*I, Rational(1, 3))
    assert isinstance(result, Pow), f"Expected Pow, got {type(result)}"

def test_mul_eval_power_imaginary_pow_negative_fractional():
    from sympy import I, Pow, Rational
    # Test Pow of imaginary numbers with negative fractional exponent
    result = Pow(2*I, Rational(-1, 3))
    assert isinstance(result, Pow), f"Expected Pow, got {type(result)}"

    result = Pow(-2*I, Rational(-1, 3))
    assert isinstance(result, Pow), f"Expected Pow, got {type(result)}"

def test_mul_eval_power_imaginary_pow_zero():
    from sympy import I, Pow
    # Test Pow of imaginary numbers with zero exponent
    result = Pow(2*I, 0)
    assert result == 1, f"Expected 1, got {result}"

    result = Pow(-2*I, 0)
    assert result == 1, f"Expected 1, got {result}"

def test_mul_eval_power_imaginary_pow_one():
    from sympy import I, Pow
    # Test Pow of imaginary numbers with exponent 1
    result = Pow(2*I, 1)
    assert result == 2*I, f"Expected 2*I, got {result}"

    result = Pow(-2*I, 1)
    assert result == -2*I, f"Expected -2*I, got {result}"

def test_mul_eval_power_imaginary_pow_two():
    from sympy import I, Pow
    # Test Pow of imaginary numbers with exponent 2
    result = Pow(2*I, 2)
    assert result == -4, f"Expected -4, got {result}"

    result = Pow(-2*I, 2)
    assert result == -4, f"Expected -4, got {result}"

def test_mul_eval_power_imaginary_pow_three():
    from sympy import I, Pow
    # Test Pow of imaginary numbers with exponent 3
    result = Pow(2*I, 3)
    assert result == -8*I, f"Expected -8*I, got {result}"

    result = Pow(-2*I, 3)
    assert result == 8*I, f"Expected 8*I, got {result}"

def test_mul_eval_power_imaginary_pow_four():
    from sympy import I, Pow
    # Test Pow of imaginary numbers with exponent 4
    result = Pow(2*I, 4)
    assert result == 16, f"Expected 16, got {result}"

    result = Pow(-2*I, 4)
    assert result == 16, f"Expected 16, got {result}"

def test_mul_eval_power_imaginary_pow_negative_one():
    from sympy import I, Pow
    # Test Pow of imaginary numbers with exponent -1
    result = Pow(2*I, -1)
    expected = -I/2
    assert result == expected, f"Expected {expected}, got {result}"

    result = Pow(-2*I, -1)
    expected = I/2
    assert result == expected, f"Expected {expected}, got {result}"

def test_mul_eval_power_imaginary_pow_negative_two():
    from sympy import I, Pow
    # Test Pow of imaginary numbers with exponent -2
    result = Pow(2*I, -2)
    expected = -Rational(1, 4)
    assert result == expected, f"Expected {expected}, got {result}"

    result = Pow(-2*I, -2)
    expected = -Rational(1, 4)
    assert result == expected, f"Expected {expected}, got {result}"

def test_mul_eval_power_imaginary_pow_negative_three():
    from sympy import I, Pow
    # Test Pow of imaginary numbers with exponent -3
    result = Pow(2*I, -3)
    expected = I/8
    assert result == expected, f"Expected {expected}, got {result}"

    result = Pow(-2*I, -3)
    expected = -I/8
    assert result == expected, f"Expected {expected}, got {result}"

def test_mul_eval_power_imaginary_pow_negative_four():
    from sympy import I, Pow
    # Test Pow of imaginary numbers with exponent -4
    result = Pow(2*I, -4)
    expected = Rational(1, 16)
    assert result == expected, f"Expected {expected}, got {result}"

    result = Pow(-2*I, -4)
    expected = Rational(1, 16)
    assert result == expected, f"Expected {expected}, got {result}"

def test_mul_eval_power_imaginary_pow_rational_negative():
    from sympy import I, Pow, Rational
    # Test Pow of imaginary