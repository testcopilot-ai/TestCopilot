import numpy as np
import xarray as xr
from xarray.core import formatting


def test_large_2d_array_repr_truncation():
    """Scenario 1: Large 2D array repr truncation"""
    da = xr.DataArray(np.random.randn(100, 5))
    result = repr(da).splitlines()
    assert len(result) < 50, f"Repr has {len(result)} lines, expected < 50"
    assert "..." in repr(da), "Repr should contain ellipsis for truncated output"


def test_large_3d_array_repr_truncation():
    """Scenario 2: Large 3D array repr truncation (MCVE example)"""
    da = xr.DataArray(np.random.randn(100, 5, 1))
    result = repr(da).splitlines()
    assert len(result) < 50, f"Repr has {len(result)} lines, expected < 50"
    assert "..." in repr(da), "Repr should contain ellipsis for truncated output"


def test_small_array_repr_not_truncated():
    """Scenario 3: Small array repr not truncated"""
    da = xr.DataArray(np.random.randn(3, 3))
    result = repr(da).splitlines()
    assert len(result) < 30, f"Small array repr has {len(result)} lines, expected < 30"
    assert "..." not in repr(da), "Small array repr should not contain ellipsis"


def test_medium_array_repr_truncation_boundary():
    """Scenario 4: Medium array repr with truncation boundary"""
    # Shape (20, 10) produces ~20 lines of array data, should be below truncation limit
    da = xr.DataArray(np.random.randn(20, 10))
    result = repr(da).splitlines()
    assert len(result) < 50, f"Medium array repr has {len(result)} lines, expected < 50"
    # Should not be truncated since it's below the limit
    assert "..." not in repr(da), "Medium array repr should not contain ellipsis"


def test_dataset_with_large_variable_repr_truncation():
    """Scenario 5: Dataset with large variable repr truncation"""
    ds = xr.Dataset({
        "large_var": xr.DataArray(np.random.randn(100, 5, 1)),
        "small_var": xr.DataArray(np.random.randn(3, 3)),
    })
    result = repr(ds).splitlines()
    assert len(result) < 100, f"Dataset repr has {len(result)} lines, expected < 100"
    assert "..." in repr(ds), "Dataset repr should contain ellipsis for truncated array"


def test_high_dimensional_array_repr_truncation():
    """Scenario 6: Array with many dimensions repr truncation"""
    da = xr.DataArray(np.random.randn(10, 10, 10, 10))
    result = repr(da).splitlines()
    assert len(result) < 50, f"4D array repr has {len(result)} lines, expected < 50"
    assert "..." in repr(da), "4D array repr should contain ellipsis for truncated output"


def test_large_array_with_nan_repr_truncation():
    """Scenario 7: Large array with NaN values repr truncation"""
    data = np.random.randn(100, 5)
    data[0, 0] = np.nan
    data[50, 2] = np.nan
    da = xr.DataArray(data)
    result = repr(da).splitlines()
    assert len(result) < 50, f"NaN array repr has {len(result)} lines, expected < 50"
    assert "..." in repr(da), "NaN array repr should contain ellipsis for truncated output"
    assert "nan" in repr(da).lower(), "NaN values should be visible in repr"