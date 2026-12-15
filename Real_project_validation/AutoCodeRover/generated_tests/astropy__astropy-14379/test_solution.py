import pytest
from astropy.coordinates import Angle
import astropy.units as u

def test_to_string_default_no_space():
    """Test that default to_string does not include space between value and unit."""
    a = Angle(3, 'deg')
    result = a.to_string(unit='mas')
    assert ' ' not in result, f"Default to_string should not have space, got: {result}"

def test_to_string_with_space():
    """Test that to_string with space=True includes a space."""
    a = Angle(3, 'deg')
    result = a.to_string(unit='mas', space=True)
    assert ' ' in result, f"to_string with space=True should have space, got: {result}"

def test_to_string_with_space_negative_value():
    """Test space option with negative angle values."""
    a = Angle(-1.5, 'deg')
    result = a.to_string(unit='arcmin', space=True)
    assert ' ' in result, f"Negative value should have space, got: {result}"

def test_to_string_with_space_multiple_units():
    """Test space option with various unit conversions."""
    a = Angle(1, 'rad')
    result_deg = a.to_string(unit='deg', space=True)
    result_arcsec = a.to_string(unit='arcsec', space=True)
    assert ' ' in result_deg, f"Degrees should have space, got: {result_deg}"
    assert ' ' in result_arcsec, f"Arcseconds should have space, got: {result_arcsec}"

def test_to_string_space_consistency_with_quantity():
    """Test that space=True produces same format as Quantity string representation."""
    a = Angle(3, 'deg')
    angle_result = a.to_string(unit='mas', space=True)
    quantity_result = str(3 * u.mas)
    assert angle_result == quantity_result, f"Angle: {angle_result}, Quantity: {quantity_result}"

def test_to_string_space_false_explicit():
    """Test that space=False explicitly produces no space."""
    a = Angle(3, 'deg')
    result = a.to_string(unit='mas', space=False)
    assert ' ' not in result, f"space=False should not have space, got: {result}"

def test_to_string_space_with_precision():
    """Test space option combined with precision parameter."""
    a = Angle(1.23456789, 'deg')
    result = a.to_string(unit='arcmin', space=True, precision=2)
    assert ' ' in result, f"Should have space with precision, got: {result}"
    # Verify the precision is still applied
    parts = result.split(' ')
    assert len(parts) == 2, f"Should have two parts separated by space, got: {result}"
    value_part = parts[0]
    # Check that the value has the correct number of decimal places
    if '.' in value_part:
        decimal_places = len(value_part.split('.')[1])
        assert decimal_places <= 2, f"Precision should be 2, got {decimal_places} decimal places"
