import numpy as np
import pandas as pd
import pytest
import xarray as xr
from xarray.core.duck_array_ops import (
    datetime_to_numeric,
    py_timedelta_to_float,
    np_timedelta64_to_float,
    timedelta_to_numeric,
)
from xarray.core.missing import get_clean_interp_index
from xarray.coding.cftimeindex import CFTimeIndex
from xarray.tests import requires_cftime


@requires_cftime
def test_interp_long_cftime_coordinates():
    """Test that interp works with long cftime coordinates (issue #3631)."""
    times = xr.cftime_range('0001', periods=3, freq='500Y')
    da = xr.DataArray(range(3), dims=['time'], coords=[times])
    result = da.interp(time=['0002-05-01'])
    assert isinstance(result, xr.DataArray)
    assert result.sizes['time'] == 1


@requires_cftime
def test_datetime_to_numeric_long_cftime():
    """Test datetime_to_numeric with long cftime ranges."""
    import cftime
    times = xr.cftime_range('0001', periods=3, freq='500Y').values
    result = datetime_to_numeric(times, datetime_unit='ns', dtype=np.float64)
    assert result.dtype == np.float64
    assert not np.any(np.isnan(result))


@requires_cftime
def test_get_clean_interp_index_long_cftime():
    """Test get_clean_interp_index with long cftime coordinates."""
    times = xr.cftime_range('0001', periods=3, freq='500Y')
    da = xr.DataArray(range(3), dims=['time'], coords=[times])
    index = get_clean_interp_index(da, dim='time')
    assert index.dtype == np.float64
    assert len(index) == 3


def test_py_timedelta_to_float_large():
    """Test py_timedelta_to_float with large timedelta values."""
    import datetime as dt
    result = py_timedelta_to_float(dt.timedelta(days=1e6), 'ns')
    expected = 86400 * 1e15
    assert result == expected


def test_timedelta_to_numeric_datetime_timedelta():
    """Test timedelta_to_numeric with datetime.timedelta input."""
    import datetime as dt
    result = timedelta_to_numeric(dt.timedelta(days=1), 'ns')
    expected = 86400 * 1e9
    assert result == expected


@requires_cftime
def test_interpolate_na_max_gap_datetime_timedelta():
    """Test interpolate_na with datetime.timedelta max_gap on CFTimeIndex."""
    import datetime as dt
    times = xr.cftime_range('2000-01-01', periods=5, freq='D')
    da = xr.DataArray([0, np.nan, 2, np.nan, 4], dims=['time'], coords=[times])
    result = da.interpolate_na(dim='time', max_gap=dt.timedelta(days=2))
    assert isinstance(result, xr.DataArray)


@requires_cftime
def test_cftimeindex_subtraction_large():
    """Test CFTimeIndex subtraction with large time differences."""
    import cftime
    index1 = CFTimeIndex([cftime.DatetimeGregorian(1, 1, 1)])
    index2 = CFTimeIndex([cftime.DatetimeGregorian(1501, 1, 1)])
    with pytest.raises(ValueError, match="exceeds the range"):
        index2 - index1


def test_np_timedelta64_to_float_large():
    """Test np_timedelta64_to_float with large values."""
    td = np.timedelta64(int(1e6), 'D')
    result = np_timedelta64_to_float(td, 'ns')
    expected = 86400 * 1e15
    np.testing.assert_allclose(result, expected)