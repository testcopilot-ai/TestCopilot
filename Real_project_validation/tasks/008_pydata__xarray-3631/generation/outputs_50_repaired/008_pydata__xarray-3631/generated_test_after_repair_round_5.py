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