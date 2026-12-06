import numpy as np
import xarray as xr
from xarray.tests import assert_allclose, assert_equal, assert_identical, raises_regex
import pytest


def test_groupby_apply_with_nan_2d_grouping():
    """Scenario 1: GroupBy apply with NaN values in a 2D grouping variable"""
    ds = xr.Dataset(
        {
            "variable": (("lat", "lon", "time"), np.arange(60.0).reshape((4, 3, 5))),
            "id": (("lat", "lon"), np.arange(12.0).reshape((4, 3))),
        },
        coords={"lat": np.arange(4), "lon": np.arange(3), "time": np.arange(5)},
    )
    ds["id"].values[0, 0] = np.nan

    def standardize(x):
        return (x - x.mean()) / x.std()

    result = ds.groupby("id").apply(standardize)
    expected = ds.copy()
    expected.variable.values[0, 0, :] = np.nan
    assert_identical(result, expected)


def test_groupby_mean_with_nan_2d_grouping():
    """Scenario 2: GroupBy reduction (mean) with NaN values in a 2D grouping variable"""
    ds = xr.Dataset(
        {
            "variable": (("lat", "lon", "time"), np.arange(60.0).reshape((4, 3, 5))),
            "id": (("lat", "lon"), np.arange(12.0).reshape((4, 3))),
        },
        coords={"lat": np.arange(4), "lon": np.arange(3), "time": np.arange(5)},
    )
    ds["id"].values[0, 0] = np.nan

    result = ds.groupby("id").mean()
    stacked = ds.stack({"xy": ["lat", "lon"]})
    expected = (
        stacked.variable.where(stacked.id.notnull()).rename({"xy": "id"}).to_dataset()
    )
    expected["id"] = stacked.id.values
    assert_identical(result, expected.dropna("id").transpose(*result.dims))


def test_groupby_mean_time_with_nan_grouping():
    """Scenario 3: GroupBy reduction along a different dimension with NaN grouping variable"""
    ds = xr.Dataset(
        {
            "variable": (("lat", "lon", "time"), np.arange(60.0).reshape((4, 3, 5))),
            "id": (("lat", "lon"), np.arange(12.0).reshape((4, 3))),
        },
        coords={"lat": np.arange(4), "lon": np.arange(3), "time": np.arange(5)},
    )
    ds["id"].values[0, 0] = np.nan

    result = ds.groupby("id").mean("time")
    expected = ds.mean("time").where(ds.id.notnull())
    assert_identical(result, expected)


def test_groupby_sum_with_nan_non_dim_coord():
    """Scenario 4: GroupBy with NaN in a 1D non-dimensional coordinate"""
    array = xr.DataArray([1, 2, 3], [("x", [1, 2, 3])])
    array["x1"] = ("x", [1, 1, np.nan])
    result = array.groupby("x1").sum()
    expected = xr.DataArray(3, [("x1", [1])])
    assert_equal(expected, result)


def test_groupby_sum_with_nat_non_dim_coord():
    """Scenario 5: GroupBy with NaT in a non-dimensional coordinate"""
    array = xr.DataArray([1, 2, 3], [("x", [1, 2, 3])])
    array["t"] = (
        "x",
        [
            np.datetime64("2001-01-01"),
            np.datetime64("2001-01-01"),
            np.datetime64("NaT"),
        ],
    )
    result = array.groupby("t").sum()
    expected = xr.DataArray(3, [("t", [np.datetime64("2001-01-01")])])
    assert_equal(expected, result)


def test_groupby_sum_with_repeated_labels_and_nan():
    """Scenario 6: GroupBy with repeated coordinate labels and NaN values"""
    array = xr.DataArray([0, 1, 2, 4, 3, 4], [("x", [np.nan, 1, 1, np.nan, 2, np.nan])])
    result = array.groupby("x").sum()
    expected = xr.DataArray([3, 3], [("x", [1, 2])])
    assert_equal(expected, result)


def test_groupby_apply_with_multiple_nans_2d_grouping():
    """Scenario 7: GroupBy apply with multiple NaN values in a 2D grouping variable"""
    ds = xr.Dataset(
        {
            "variable": (("lat", "lon", "time"), np.arange(60.0).reshape((4, 3, 5))),
            "id": (("lat", "lon"), np.arange(12.0).reshape((4, 3))),
        },
        coords={"lat": np.arange(4), "lon": np.arange(3), "time": np.arange(5)},
    )
    ds["id"].values[0, 0] = np.nan
    ds["id"].values[3, 0] = np.nan
    ds["id"].values[-1, -1] = np.nan

    def standardize(x):
        return (x - x.mean()) / x.std()

    result = ds.groupby("id").apply(standardize)
    expected = ds.copy()
    expected.variable.values[0, 0, :] = np.nan
    expected.variable.values[3, 0, :] = np.nan
    expected.variable.values[-1, -1, :] = np.nan
    assert_identical(result, expected)