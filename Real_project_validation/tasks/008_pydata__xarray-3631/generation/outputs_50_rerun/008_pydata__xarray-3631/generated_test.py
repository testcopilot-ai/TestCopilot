import numpy as np
import xarray as xr
import pytest

requires_cftime = pytest.mark.skipif(
    not hasattr(xr, "cftime_range"), reason="cftime not installed"
)


@requires_cftime
def test_interp_cftime_long_range():
    """Test interpolation with cftime coordinates using a long time range
    that previously caused a TypeError due to overflow in timedelta conversion."""
    times = xr.cftime_range("0001", periods=3, freq="500Y")
    da = xr.DataArray(range(3), dims=["time"], coords=[times])
    result = da.interp(time=["0002-05-01"])
    assert result is not None
    assert result.sizes["time"] == 1


@requires_cftime
def test_interp_cftime_standard_calendar():
    """Test interpolation with cftime coordinates using a standard calendar
    and moderate time range that should work correctly."""
    times = xr.cftime_range("2000", periods=5, freq="7D", calendar="standard")
    da = xr.DataArray(range(5), dims=["time"], coords=[times])
    result = da.interp(time=["2000-01-10"])
    assert result is not None
    assert result.sizes["time"] == 1


@requires_cftime
def test_interp_cftime_non_standard_calendar():
    """Test interpolation with cftime coordinates using a non-standard calendar
    and a long time range."""
    times = xr.cftime_range("0001", periods=3, freq="500Y", calendar="360_day")
    da = xr.DataArray(range(3), dims=["time"], coords=[times])
    result = da.interp(time=["0002-05-01"])
    assert result is not None
    assert result.sizes["time"] == 1


@requires_cftime
def test_interp_cftime_out_of_range():
    """Test interpolation with cftime coordinates where the target time is
    outside the range of the source times."""
    times = xr.cftime_range("0001", periods=3, freq="500Y")
    da = xr.DataArray(range(3), dims=["time"], coords=[times])
    result = da.interp(time=["3000-01-01"])
    assert result is not None
    assert result.sizes["time"] == 1


@requires_cftime
def test_interp_cftime_exact_match():
    """Test interpolation with cftime coordinates where the target time
    exactly matches one of the source times."""
    times = xr.cftime_range("0001", periods=3, freq="500Y")
    da = xr.DataArray(range(3), dims=["time"], coords=[times])
    result = da.interp(time=["0001-01-01"])
    assert result is not None
    assert result.sizes["time"] == 1
    np.testing.assert_allclose(result.values, [0])


@requires_cftime
def test_interp_cftime_multiple_targets():
    """Test interpolation with cftime coordinates using multiple target times."""
    times = xr.cftime_range("0001", periods=3, freq="500Y")
    da = xr.DataArray(range(3), dims=["time"], coords=[times])
    result = da.interp(time=["0002-05-01", "0003-01-01"])
    assert result is not None
    assert result.sizes["time"] == 2


@requires_cftime
def test_interp_cftime_dataset():
    """Test interpolation with cftime coordinates using a Dataset."""
    times = xr.cftime_range("0001", periods=3, freq="500Y")
    ds = xr.Dataset({"var": ("time", range(3))}, coords={"time": times})
    result = ds.interp(time=["0002-05-01"])
    assert result is not None
    assert result.sizes["time"] == 1


@requires_cftime
def test_interp_cftime_very_large_offset():
    """Test interpolation with cftime coordinates where the source times
    have a very large offset (e.g., year 1) and the target time is also
    in the distant past."""
    times = xr.cftime_range("0001", periods=3, freq="1000Y")
    da = xr.DataArray(range(3), dims=["time"], coords=[times])
    result = da.interp(time=["0002-05-01"])
    assert result is not None
    assert result.sizes["time"] == 1