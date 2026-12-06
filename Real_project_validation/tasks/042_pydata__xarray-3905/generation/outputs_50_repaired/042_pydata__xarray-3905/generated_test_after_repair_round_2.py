import numpy as np
import xarray as xr
from xarray.core import formatting


def test_large_array_repr_length():
    """Test that repr of large DataArray is truncated to a reasonable number of lines."""
    da = xr.DataArray(np.random.randn(100, 5, 1))
    result = repr(da).splitlines()
    assert len(result) < 50, f"Expected repr to have less than 50 lines, got {len(result)}"


def test_large_array_repr_length_500_6_1():
    """Test that repr of larger DataArray is truncated."""
    da = xr.DataArray(np.random.randn(500, 6, 1))
    result = repr(da).splitlines()
    assert len(result) < 50, f"Expected repr to have less than 50 lines, got {len(result)}"


def test_small_array_repr_length():
    """Test that repr of small DataArray is not truncated incorrectly."""
    da = xr.DataArray(np.random.randn(10, 10))
    result = repr(da).splitlines()
    assert len(result) < 50, f"Expected repr to have less than 50 lines, got {len(result)}"


def test_minimal_array_repr_length():
    """Test that repr of minimal DataArray is short."""
    da = xr.DataArray(np.random.randn(1, 1, 1))
    result = repr(da).splitlines()
    assert len(result) < 50, f"Expected repr to have less than 50 lines, got {len(result)}"


def test_large_1d_array_repr_length():
    """Test that repr of large 1D DataArray is truncated."""
    da = xr.DataArray(np.random.randn(1000, 1))
    result = repr(da).splitlines()
    assert len(result) < 50, f"Expected repr to have less than 50 lines, got {len(result)}"


def test_moderate_array_repr_length():
    """Test that repr of moderately large DataArray is truncated."""
    da = xr.DataArray(np.random.randn(50, 50))
    result = repr(da).splitlines()
    assert len(result) < 50, f"Expected repr to have less than 50 lines, got {len(result)}"


def test_large_3d_array_repr_length():
    """Test that repr of large 3D DataArray is truncated."""
    da = xr.DataArray(np.random.randn(200, 2, 2))
    result = repr(da).splitlines()
    assert len(result) < 50, f"Expected repr to have less than 50 lines, got {len(result)}"


def test_large_2d_array_repr_length():
    """Test that repr of large 2D DataArray with many rows is truncated."""
    da = xr.DataArray(np.random.randn(5, 100))
    result = repr(da).splitlines()
    assert len(result) < 50, f"Expected repr to have less than 50 lines, got {len(result)}"