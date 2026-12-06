import numpy as np
import xarray as xr
from xarray.core import formatting


def test_large_array_repr_length():
    """Test that repr of large DataArray is truncated to a reasonable number of lines."""
    da = xr.DataArray(np.random.randn(100, 5, 1))
    result = repr(da).splitlines()
    assert len(result) < 50, f"Expected repr to have less than 50 lines, got {len(result)}"


def test_large_array_repr_contains_ellipsis():
    """Test that repr of large DataArray contains ellipsis to indicate truncation."""
    da = xr.DataArray(np.random.randn(500, 6, 1))
    result = repr(da)
    assert "..." in result, "Expected repr to contain ellipsis for truncated output"


def test_small_array_repr_not_truncated():
    """Test that repr of small DataArray shows all rows without truncation."""
    da = xr.DataArray(np.random.randn(10, 3))
    result = repr(da).splitlines()
    # Should have at least 10 lines for the data rows plus header/footer
    assert len(result) >= 10, f"Expected repr to have at least 10 lines, got {len(result)}"


def test_single_row_array_repr():
    """Test that repr of single-row DataArray shows the row without truncation."""
    da = xr.DataArray(np.random.randn(1, 5))
    result = repr(da).splitlines()
    # Should have at least 1 line for the data row plus header/footer
    assert len(result) >= 1, f"Expected repr to have at least 1 line, got {len(result)}"


def test_large_2d_array_repr_length():
    """Test that repr of large 2D DataArray is truncated."""
    da = xr.DataArray(np.random.randn(50, 50))
    result = repr(da).splitlines()
    assert len(result) < 50, f"Expected repr to have less than 50 lines, got {len(result)}"


def test_very_large_1d_array_repr_length():
    """Test that repr of very large 1D DataArray is truncated."""
    da = xr.DataArray(np.random.randn(1000, 1))
    result = repr(da).splitlines()
    assert len(result) < 50, f"Expected repr to have less than 50 lines, got {len(result)}"


def test_large_single_column_array_repr_length():
    """Test that repr of large single-column DataArray is truncated."""
    da = xr.DataArray(np.random.randn(200, 1))
    result = repr(da).splitlines()
    assert len(result) < 50, f"Expected repr to have less than 50 lines, got {len(result)}"