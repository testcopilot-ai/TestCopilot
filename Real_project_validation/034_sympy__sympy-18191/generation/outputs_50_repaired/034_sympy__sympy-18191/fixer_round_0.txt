from sympy import sqrt, tan, I, Pow

def test_issue_18190():
    result = sqrt(1 / tan(1 + I))
    expected = 1 / sqrt(tan(1 + I))
    assert result == expected
    assert isinstance(result, Pow)