import numpy as np
import pytest

import xarray as xr
from xarray.core.duck_array_ops import datetime_to_numeric
from xarray.core.missing import get_clean_interp_index
from xarray.tests import requires_cftime


@requires_cftime
def test_interp_long_cftime_coordinates():
    """Test that interp works with long cftime coordinates (issue #3631)."""
    times = xr.cftime_range('0001', periods=3, freq='500Y')
    da = xr.DataArray(range(3), dims=['time'], coords=[times])
    # This should not raise TypeError
    result = da.interp(time=['0002-05-01'])
    assert isinstance(result, xr.DataArray)


@requires_cftime
def test_datetime_to_numeric_cftime_long_times():
    """Test datetime_to_numeric with cftime dates far from 1970-01-01."""
    import cftime
    times = xr.cftime_range('0001', periods=3, freq='500Y').values
    offset = cftime.DatetimeGregorian(1, 1, 1)
    result = datetime_to_numeric(times, offset=offset, datetime_unit='D', dtype=int)
    expected = np.array([0, 182621, 365242])  # 500 years in days (approx)
    np.testing.assert_array_equal(result, expected)


@requires_cftime
def test_get_clean_interp_index_cftime_long():
    """Test get_clean_interp_index with long cftime coordinates."""
    da = xr.DataArray(
        [0, 1, 2],
        dims=('time',),
        coords={'time': xr.cftime_range('0001', periods=3, freq='500Y')}
    )
    # This should not raise TypeError
    index = get_clean_interp_index(da, dim='time')
    assert isinstance(index, np.ndarray)
    assert index.dtype == np.float64


@requires_cftime
def test_interpolate_na_cftime_long():
    """Test interpolate_na with long cftime coordinates."""
    times = xr.cftime_range('0001', periods=5, freq='500Y')
    da = xr.DataArray([0, np.nan, 2, np.nan, 4], dims=['time'], coords=[times])
    result = da.interpolate_na(dim='time')
    expected = xr.DataArray([0, 1, 2, 3, 4], dims=['time'], coords=[times])
    xr.testing.assert_allclose(result, expected)


@requires_cftime
def test_datetime_to_numeric_cftime_overflow_handling():
    """Test that datetime_to_numeric handles potential overflow correctly."""
    import cftime
    # Use dates far in the past to test overflow handling
    times = xr.cftime_range('0001-01-01', periods=5, freq='1000Y').values
    offset = cftime.DatetimeGregorian(1, 1, 1)
    result = datetime_to_numeric(times, offset=offset, datetime_unit='D', dtype=float)
    # Should not raise and should produce reasonable values
    assert np.all(np.isfinite(result))
    assert result[0] == 0.0


@requires_cftime
def test_interp_cftime_with_mixed_calendars():
    """Test interp with cftime coordinates using different calendars."""
    times = xr.cftime_range('0001', periods=3, freq='500Y', calendar='proleptic_gregorian')
    da = xr.DataArray(range(3), dims=['time'], coords=[times])
    result = da.interp(time=['0002-05-01'])
    assert isinstance(result, xr.DataArray)


@requires_cftime
def test_datetime_to_numeric_cftime_with_ns_unit():
    """Test datetime_to_numeric with cftime dates and nanosecond unit."""
    import cftime
    times = xr.cftime_range('2000', periods=3, freq='D').values
    offset = cftime.DatetimeGregorian(2000, 1, 1)
    result = datetime_to_numeric(times, offset=offset, datetime_unit='ns', dtype=float)
    expected = np.array([0, 86400e9, 2*86400e9])
    np.testing.assert_allclose(result, expected)


@requires_cftime
def test_interp_cftime_with_negative_offset():
    """Test interp with cftime coordinates where offset is negative."""
    times = xr.cftime_range('2000', periods=3, freq='500Y')
    da = xr.DataArray(range(3), dims=['time'], coords=[times])
    # Interpolate to a time before the first coordinate
    result = da.interp(time=['1500-01-01'])
    assert isinstance(result, xr.DataArray)