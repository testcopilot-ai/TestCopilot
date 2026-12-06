import numpy as np
import xarray as xr
from xarray.core import formatting


def test_large_array_repr_length():
    """Test that repr of large DataArray is truncated to a reasonable number of lines."""
    da = xr.DataArray(np.random.randn(100, 5, 1))
    result = repr(da).splitlines()
    assert len(result) < 50, f"Expected repr to have less than 50 lines, got {len(result)}"