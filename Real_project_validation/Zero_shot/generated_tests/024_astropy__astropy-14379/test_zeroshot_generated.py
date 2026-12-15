import pytest
from astropy.coordinates import Angle
import astropy.units as u

def test_angle_to_string_includes_space():
    """Test that Angle.to_string includes a space between value and unit."""
    a = Angle(3, 'deg')
    result = a.to_string(unit='mas')
    assert ' ' in result, f"Expected space between value and unit, got: {result!r}"
    # Check that the space is between value and unit
    parts = result.split(' ')
    assert len(parts) == 2, f"Expected exactly two parts separated by space, got: {result!r}"
    value_str, unit_str = parts
    # Verify value is numeric and unit is 'mas'
    float(value_str)  # should not raise
    assert unit_str == 'mas', f"Expected unit 'mas', got {unit_str!r}"

def test_angle_to_string_default_unit():
    """Test that default unit also gets a space."""
    a = Angle(3.2, u.radian)
    result = a.to_string()
    assert ' ' in result, f"Expected space between value and unit, got: {result!r}"
    parts = result.split(' ')
    assert len(parts) == 2
    float(parts[0])
    assert parts[1] == 'rad'

def test_angle_to_string_microarcsecond():
    """Test with microarcsecond unit."""
    a = Angle(4.2, u.microarcsecond)
    result = a.to_string()
    assert ' ' in result, f"Expected space between value and unit, got: {result!r}"
    parts = result.split(' ')
    assert len(parts) == 2
    float(parts[0])
    assert parts[1] == 'uarcsec'

def test_angle_to_string_latex_format():
    """Test that LaTeX format includes a thin space (\\;)."""
    a = Angle(1.113355, unit=u.radian)
    result = a.to_string(format='latex')
    assert r'\;' in result, f"Expected LaTeX thin space in: {result!r}"
    # Also check that the unit is present
    assert r'\mathrm{rad}' in result

def test_angle_to_string_latex_inline_format():
    """Test that LaTeX inline format includes a thin space."""
    a = Angle(1.113355, unit=u.radian)
    result = a.to_string(format='latex_inline')
    assert r'\;' in result, f"Expected LaTeX thin space in: {result!r}"
    assert r'\mathrm{rad}' in result

def test_angle_to_string_unicode_format():
    """Test that unicode format includes a space."""
    a = Angle(1.113355, unit=u.radian)
    result = a.to_string(format='unicode')
    assert ' ' in result, f"Expected space in unicode format, got: {result!r}"
    parts = result.split(' ')
    assert len(parts) == 2
    float(parts[0])
    assert parts[1] == 'rad'

def test_angle_to_string_decimal_generic():
    """Test decimal generic format includes space."""
    angle = Angle(2.0, unit=u.degree)
    result = angle.to_string(decimal=True, format='generic')
    assert ' ' in result, f"Expected space in decimal generic, got: {result!r}"
    parts = result.split(' ')
    assert len(parts) == 2
    float(parts[0])
    assert parts[1] == 'deg'

def test_angle_to_string_decimal_latex():
    """Test decimal latex format includes thin space for non-superscript units."""
    angle = Angle(4.0, unit=u.radian)
    result = angle.to_string(decimal=True, format='latex')
    assert r'\;' in result, f"Expected LaTeX thin space in: {result!r}"
    assert r'\mathrm{rad}' in result

def test_angle_to_string_decimal_unicode():
    """Test decimal unicode format includes space for non-superscript units."""
    angle = Angle(4.0, unit=u.radian)
    result = angle.to_string(decimal=True, format='unicode')
    assert ' ' in result, f"Expected space in unicode format, got: {result!r}"
    parts = result.split(' ')
    assert len(parts) == 2
    float(parts[0])
    assert parts[1] == 'rad'

def test_angle_to_string_precision():
    """Test that precision formatting also includes space."""
    a = Angle(3.0, unit=u.rad)
    result = a.to_string(precision=3, sep='fromunit')
    assert ' ' in result, f"Expected space in precision format, got: {result!r}"
    parts = result.split(' ')
    assert len(parts) == 2
    assert parts[0] == '3.000'
    assert parts[1] == 'rad'

def test_angle_to_string_large_value():
    """Test with large value and specific unit."""
    a = Angle(3, 'deg')
    result = a.to_string(unit='mas')
    assert ' ' in result, f"Expected space between value and unit, got: {result!r}"
    parts = result.split(' ')
    assert len(parts) == 2
    # Value should be 1.08e+07
    assert float(parts[0]) == pytest.approx(1.08e7, rel=1e-2)
    assert parts[1] == 'mas'

def test_angle_to_string_superscript_units_no_extra_space():
    """Test that superscript units (degree, arcmin, arcsec) don't get extra space in LaTeX."""
    # Degree superscript
    a = Angle(2.0, unit=u.degree)
    result = a.to_string(decimal=True, format='latex')
    # Should have superscript format without extra space before unit
    assert r'^{\\circ}' in result
    # The thin space should not be present for superscript units
    # Actually the patch adds thin space only if "^" not in unit_string
    # For degree, the unit_string contains "^" so no thin space added
    assert r'\;' not in result, f"Superscript units should not have thin space: {result!r}"

    # Hour angle superscript
    a = Angle(3.0, unit=u.hourangle)
    result = a.to_string(decimal=True, format='latex')
    assert r'^{h}' in result
    assert r'\;' not in result, f"Superscript units should not have thin space: {result!r}"

def test_angle_to_string_array():
    """Test that array angles also get spaces."""
    import numpy as np
    a = Angle([np.nan, 1, 0] * u.rad)
    result = a.to_string()
    # Should have spaces between values and units
    assert '1 rad' in result or '1.0 rad' in result
    assert '0 rad' in result or '0.0 rad' in result
    # Check that nan is present without unit
    assert 'nan' in result