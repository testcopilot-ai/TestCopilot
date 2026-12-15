import numpy as np
import pytest
import xarray as xr


def test_truncate_repr_small_array():
    """Test that small arrays are not truncated."""
    arr = xr.DataArray(np.random.rand(5, 3))
    repr_str = repr(arr)
    assert "..." not in repr_str
    assert "Deleted" not in repr_str


def test_truncate_repr_large_array():
    """Test that large arrays are truncated."""
    arr = xr.DataArray(np.random.rand(100, 5, 1))
    repr_str = repr(arr)
    assert "..." in repr_str or "Deleted" in repr_str


def test_truncate_repr_very_large_array():
    """Test that very large arrays are truncated with proper formatting."""
    arr = xr.DataArray(np.random.rand(500, 6, 1))
    repr_str = repr(arr)
    assert "..." in repr_str or "Deleted" in repr_str
    # Check that the first few lines are shown
    assert "array([[" in repr_str
    # Check that the last few lines are shown
    assert "]]])" in repr_str or "]]])" in repr_str


def test_truncate_repr_line_count():
    """Test that the truncation happens around 40 lines."""
    # Create an array that would produce exactly 40 lines of output
    arr_40 = xr.DataArray(np.random.rand(40, 1))
    repr_40 = repr(arr_40)
    # Create an array that would produce more than 40 lines
    arr_41 = xr.DataArray(np.random.rand(41, 1))
    repr_41 = repr(arr_41)
    # The 40-line array should not be truncated
    assert "..." not in repr_40 or "Deleted" not in repr_40
    # The 41-line array should be truncated
    assert "..." in repr_41 or "Deleted" in repr_41


def test_truncate_repr_preserves_structure():
    """Test that truncated repr still shows array structure."""
    arr = xr.DataArray(np.random.rand(100, 5, 1))
    repr_str = repr(arr)
    # Should still show dimensions
    assert "Dimensions without coordinates:" in repr_str
    # Should still show the array header
    assert "<xarray.DataArray" in repr_str
    # Should show the array opening
    assert "array([[" in repr_str
    # Should show the array closing
    assert "]]])" in repr_str


def test_truncate_repr_2d_array():
    """Test truncation for 2D arrays."""
    arr = xr.DataArray(np.random.rand(200, 3))
    repr_str = repr(arr)
    assert "..." in repr_str or "Deleted" in repr_str
    # Should show first few rows
    assert "array([[" in repr_str
    # Should show last few rows
    assert "]])" in repr_str


def test_truncate_repr_1d_array():
    """Test that 1D arrays are not truncated (they are short)."""
    arr = xr.DataArray(np.random.rand(1000))
    repr_str = repr(arr)
    # 1D arrays should not be truncated as they are displayed on one line
    assert "..." not in repr_str
    assert "Deleted" not in repr_str


def test_truncate_repr_with_coords():
    """Test truncation with coordinate labels."""
    arr = xr.DataArray(
        np.random.rand(100, 5),
        dims=["x", "y"],
        coords={"x": range(100), "y": range(5)}
    )
    repr_str = repr(arr)
    assert "..." in repr_str or "Deleted" in repr_str
    # Should still show coordinates
    assert "Coordinates:" in repr_str
