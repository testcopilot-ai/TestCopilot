import pytest
import numpy as np
import xarray as xr
from xarray.coding.times import _decode_cf_datetime
from xarray.core.duck_array_ops import datetime_to_numeric
from xarray.core.missing import _floatize_x
from xarray.core.variable import Variable
import pandas as pd
import cftime

# Test 1: interp with long cftime coordinates raises TypeError (original bug)
def test_interp_long_cftime_coordinates_raises_error():
    times = xr.cftime_range('0001', periods=3, freq='500Y')
    da = xr.DataArray(range(3), dims=['time'], coords=[times])
    with pytest.raises(TypeError):
        da.interp(time=['0002-05-01'])

# Test 2: datetime_to_numeric with large timedelta values
def test_datetime_to_numeric_large_timedelta():
    # Create a cftime datetime array with large offsets
    times = xr.cftime_range('0001', periods=3, freq='500Y')
    offset = times[0]
    numeric = datetime_to_numeric(times.values, offset=offset.values, datetime_unit='D', dtype=np.float64)
    assert np.all(np.isfinite(numeric))

# Test 3: _floatize_x with long cftime coordinates
def test_floatize_x_long_cftime():
    times = xr.cftime_range('0001', periods=3, freq='500Y')
    x = [Variable(['time'], times.values)]
    new_x = [Variable(['time'], [cftime.DatetimeGregorian(2, 5, 1)])]
    # This should not raise TypeError
    result = _floatize_x(x, new_x)
    assert len(result) == 2

# Test 4: interp with cftime coordinates that have large offsets
def test_interp_cftime_large_offset():
    times = xr.cftime_range('0001', periods=3, freq='1000Y')
    da = xr.DataArray(range(3), dims=['time'], coords=[times])
    # Should not raise TypeError
    result = da.interp(time=['1002-05-01'])
    assert isinstance(result, xr.DataArray)

# Test 5: datetime_to_numeric with cftime timedelta objects
def test_datetime_to_numeric_cftime_timedelta():
    times = xr.cftime_range('0001', periods=3, freq='500Y')
    offset = times[0]
    # Create timedelta objects by subtracting offset
    timedeltas = [t - offset.values for t in times.values]
    # This should not raise TypeError
    numeric = datetime_to_numeric(np.array(timedeltas), offset=offset.values, datetime_unit='D', dtype=np.float64)
    assert np.all(np.isfinite(numeric))

# Test 6: interp with cftime coordinates and multiple interpolation points
def test_interp_cftime_multiple_points():
    times = xr.cftime_range('0001', periods=3, freq='500Y')
    da = xr.DataArray(range(3), dims=['time'], coords=[times])
    # Should not raise TypeError
    result = da.interp(time=['0002-05-01', '1002-05-01'])
    assert isinstance(result, xr.DataArray)
    assert len(result.time) == 2

# Test 7: interp with cftime coordinates and method='linear'
def test_interp_cftime_linear_method():
    times = xr.cftime_range('0001', periods=3, freq='500Y')
    da = xr.DataArray(range(3), dims=['time'], coords=[times])
    # Should not raise TypeError
    result = da.interp(time=['0002-05-01'], method='linear')
    assert isinstance(result, xr.DataArray)

# Test 8: interp with cftime coordinates and assume_sorted=True
def test_interp_cftime_assume_sorted():
    times = xr.cftime_range('0001', periods=3, freq='500Y')
    da = xr.DataArray(range(3), dims=['time'], coords=[times])
    # Should not raise TypeError
    result = da.interp(time=['0002-05-01'], assume_sorted=True)
    assert isinstance(result, xr.DataArray)

# Test 9: interp with cftime coordinates and kwargs
def test_interp_cftime_with_kwargs():
    times = xr.cftime_range('0001', periods=3, freq='500Y')
    da = xr.DataArray(range(3), dims=['time'], coords=[times])
    # Should not raise TypeError
    result = da.interp(time=['0002-05-01'], kwargs={'fill_value': 'extrapolate'})
    assert isinstance(result, xr.DataArray)

# Test 10: interp with cftime coordinates and multiple dimensions
def test_interp_cftime_multidim():
    times = xr.cftime_range('0001', periods=3, freq='500Y')
    da = xr.DataArray(np.random.rand(3, 4), dims=['time', 'x'], coords={'time': times, 'x': range(4)})
    # Should not raise TypeError
    result = da.interp(time=['0002-05-01'])
    assert isinstance(result, xr.DataArray)
