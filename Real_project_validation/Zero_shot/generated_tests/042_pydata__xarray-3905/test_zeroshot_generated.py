import pytest
import numpy as np
import xarray as xr


def test_large_array_repr_truncated():
    """Test that repr of large DataArray is truncated to reasonable line count."""
    da = xr.DataArray(np.random.randn(100, 5, 1))
    result = repr(da).splitlines()
    # The buggy version would produce ~600 lines; fixed version should be < 50
    assert len(result) < 50


def test_small_array_repr_not_truncated():
    """Test that repr of small DataArray is not truncated."""
    da = xr.DataArray(np.random.randn(3, 4))
    result = repr(da).splitlines()
    # Small arrays should be fully displayed
    assert len(result) < 30


def test_medium_array_repr_truncated():
    """Test that repr of medium-sized DataArray is truncated appropriately."""
    da = xr.DataArray(np.random.randn(50, 10))
    result = repr(da).splitlines()
    # Should be truncated to reasonable length
    assert len(result) < 50


def test_large_array_repr_contains_ellipsis():
    """Test that truncated repr contains '...' to indicate truncation."""
    da = xr.DataArray(np.random.randn(100, 5, 1))
    result = repr(da)
    assert "..." in result


def test_small_array_repr_no_ellipsis():
    """Test that small array repr does not contain '...'."""
    da = xr.DataArray(np.random.randn(3, 4))
    result = repr(da)
    assert "..." not in result


def test_large_array_repr_shows_first_and_last_lines():
    """Test that truncated repr shows first and last lines of array."""
    da = xr.DataArray(np.random.randn(100, 5, 1))
    result = repr(da).splitlines()
    # Should start with array opening and end with closing
    assert result[0].startswith("array([[[")
    assert result[-1].endswith("]]])")


def test_large_array_repr_contains_dimension_info():
    """Test that truncated repr still shows dimension information."""
    da = xr.DataArray(np.random.randn(100, 5, 1))
    result = repr(da)
    assert "Dimensions without coordinates: dim_0, dim_1, dim_2" in result


def test_large_array_repr_contains_dataarray_header():
    """Test that truncated repr still shows DataArray header."""
    da = xr.DataArray(np.random.randn(100, 5, 1))
    result = repr(da)
    assert "<xarray.DataArray" in result


def test_large_array_repr_contains_dimension_sizes():
    """Test that truncated repr shows dimension sizes."""
    da = xr.DataArray(np.random.randn(100, 5, 1))
    result = repr(da)
    assert "(dim_0: 100, dim_1: 5, dim_2: 1)" in result


def test_large_array_repr_not_excessively_long():
    """Test that even very large arrays produce reasonably short repr."""
    da = xr.DataArray(np.random.randn(500, 6, 1))
    result = repr(da).splitlines()
    assert len(result) < 50