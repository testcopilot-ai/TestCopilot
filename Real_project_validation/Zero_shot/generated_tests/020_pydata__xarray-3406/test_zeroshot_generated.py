import numpy as np
import xarray as xr
import pytest


def test_groupby_apply_with_nan_groups():
    """Test that groupby().apply() works when group variable has NaN values."""
    ds = xr.Dataset()
    ds["variable"] = xr.DataArray(
        np.random.rand(4, 3, 5),
        {"lat": np.arange(4), "lon": np.arange(3), "time": np.arange(5)},
        ("lat", "lon", "time"),
    )
    ds["id"] = xr.DataArray(
        np.arange(12.0).reshape((4, 3)),
        {"lat": np.arange(4), "lon": np.arange(3)},
        ("lat", "lon"),
    )
    ds["id"].values[0, 0] = np.nan

    def standardize(x):
        return (x - x.mean()) / x.std()

    # This should not raise an IndexError
    result = ds.groupby("id").apply(standardize)
    assert isinstance(result, xr.Dataset)


def test_groupby_apply_with_nan_groups_1d():
    """Test with 1D data and NaN group labels."""
    x = xr.DataArray([1.0, 2.0, 3.0, 4.0, 5.0], dims="x")
    x["group"] = ("x", [np.nan, 1.0, 1.0, 2.0, np.nan])

    def add_one(arr):
        return arr + 1

    result = x.groupby("group").apply(add_one)
    expected = xr.DataArray(
        [np.nan, 3.0, 4.0, 5.0, np.nan],
        dims="x",
        coords={"group": ("x", [np.nan, 1.0, 1.0, 2.0, np.nan])},
    )
    assert result.equals(expected)


def test_groupby_apply_with_all_nan_group():
    """Test when all values in a group are NaN."""
    x = xr.DataArray([1.0, 2.0, 3.0], dims="x")
    x["group"] = ("x", [np.nan, np.nan, np.nan])

    def add_one(arr):
        return arr + 1

    result = x.groupby("group").apply(add_one)
    expected = xr.DataArray(
        [np.nan, np.nan, np.nan],
        dims="x",
        coords={"group": ("x", [np.nan, np.nan, np.nan])},
    )
    assert result.equals(expected)


def test_groupby_apply_with_nan_groups_and_reduction():
    """Test groupby reduction with NaN groups."""
    x = xr.DataArray([1.0, 2.0, 3.0, 4.0, 5.0], dims="x")
    x["group"] = ("x", [np.nan, 1.0, 1.0, 2.0, np.nan])

    result = x.groupby("group").sum()
    expected = xr.DataArray([5.0, 4.0], dims="group", coords={"group": [1.0, 2.0]})
    assert result.equals(expected)


def test_groupby_apply_with_nan_groups_2d():
    """Test with 2D data and NaN group labels."""
    ds = xr.Dataset()
    ds["variable"] = xr.DataArray(
        np.arange(12.0).reshape((4, 3)),
        {"lat": np.arange(4), "lon": np.arange(3)},
        ("lat", "lon"),
    )
    ds["id"] = xr.DataArray(
        np.arange(12.0).reshape((4, 3)),
        {"lat": np.arange(4), "lon": np.arange(3)},
        ("lat", "lon"),
    )
    ds["id"].values[0, 0] = np.nan
    ds["id"].values[2, 1] = np.nan

    def standardize(x):
        return (x - x.mean()) / x.std()

    result = ds.groupby("id").apply(standardize)
    assert isinstance(result, xr.Dataset)
    # Check that NaN positions are preserved
    assert np.isnan(result.variable.values[0, 0])
    assert np.isnan(result.variable.values[2, 1])