import numpy as np
import pandas as pd
import xarray as xr
from xarray.tests import assert_equal, assert_identical
from xarray.core.indexes import PandasIndex


class TestAssignCoordsCustomIndex:
    def test_assign_coords_custom_index_side_effect(self) -> None:
        """Test that assigning new coordinates do not reset other dimension coord indexes
        to default (pandas) index (https://github.com/pydata/xarray/issues/7346)"""
        class CustomIndex(PandasIndex):
            pass

        ds = (
            xr.Dataset(coords={"x": [1, 2, 3]})
            .drop_indexes("x")
            .set_xindex("x", CustomIndex)
        )
        actual = ds.assign_coords(y=[4, 5, 6])
        assert isinstance(actual.xindexes["x"], CustomIndex)

    def test_assign_coords_preserves_custom_index_with_non_dim_coord(self) -> None:
        """Test that assigning a non-dimension coordinate preserves custom index"""
        class CustomIndex(PandasIndex):
            pass

        ds = (
            xr.Dataset(coords={"x": [1, 2, 3], "a": ("x", [10, 20, 30])})
            .drop_indexes("x")
            .set_xindex("x", CustomIndex)
        )
        actual = ds.assign_coords(b=42)
        assert isinstance(actual.xindexes["x"], CustomIndex)

    def test_assign_coords_preserves_custom_index_with_dataarray_coord(self) -> None:
        """Test that assigning a DataArray coordinate preserves custom index"""
        class CustomIndex(PandasIndex):
            pass

        ds = (
            xr.Dataset(coords={"x": [1, 2, 3]})
            .drop_indexes("x")
            .set_xindex("x", CustomIndex)
        )
        y_da = xr.DataArray([4, 5, 6], dims="x", coords={"x": [1, 2, 3]})
        actual = ds.assign_coords(y=y_da)
        assert isinstance(actual.xindexes["x"], CustomIndex)

    def test_assign_coords_preserves_custom_index_with_scalar_coord(self) -> None:
        """Test that assigning a scalar coordinate preserves custom index"""
        class CustomIndex(PandasIndex):
            pass

        ds = (
            xr.Dataset(coords={"x": [1, 2, 3]}, data_vars={"data": ("x", [1, 2, 3])})
            .drop_indexes("x")
            .set_xindex("x", CustomIndex)
        )
        actual = ds.assign_coords(z=42)
        assert isinstance(actual.xindexes["x"], CustomIndex)

    def test_assign_coords_replaces_custom_index_with_plain_array(self) -> None:
        """Test that assigning a plain array replaces custom index with default"""
        class CustomIndex(PandasIndex):
            pass

        ds = (
            xr.Dataset(coords={"x": [1, 2, 3]})
            .drop_indexes("x")
            .set_xindex("x", CustomIndex)
        )
        actual = ds.assign_coords(x=[10, 20, 30])
        assert not isinstance(actual.xindexes["x"], CustomIndex)

    def test_assign_coords_preserves_custom_index_with_other_dim_coord(self) -> None:
        """Test that assigning a coordinate preserves custom index when other dims exist"""
        class CustomIndex(PandasIndex):
            pass

        ds = (
            xr.Dataset(coords={"x": [1, 2, 3], "y": [4, 5, 6]})
            .drop_indexes("x")
            .set_xindex("x", CustomIndex)
        )
        actual = ds.assign_coords(z=[7, 8, 9])
        assert isinstance(actual.xindexes["x"], CustomIndex)

    def test_assign_coords_updates_custom_index_with_dataarray(self) -> None:
        """Test that assigning a DataArray with custom index updates the index"""
        class CustomIndex1(PandasIndex):
            pass

        class CustomIndex2(PandasIndex):
            pass

        ds = (
            xr.Dataset(coords={"x": [1, 2, 3]})
            .drop_indexes("x")
            .set_xindex("x", CustomIndex1)
        )
        x_da = xr.DataArray([10, 20, 30], dims="x", coords={"x": [10, 20, 30]})
        x_da = x_da.drop_indexes("x").set_xindex("x", CustomIndex2)
        actual = ds.assign_coords(x=x_da)
        assert isinstance(actual.xindexes["x"], CustomIndex2)

    def test_assign_coords_replaces_custom_index_with_plain_list(self) -> None:
        """Test that assigning a plain list replaces custom index with default"""
        class CustomIndex(PandasIndex):
            pass

        ds = (
            xr.Dataset(coords={"x": [1, 2, 3]})
            .drop_indexes("x")
            .set_xindex("x", CustomIndex)
        )
        actual = ds.assign_coords(x=[10, 20, 30])
        assert not isinstance(actual.xindexes["x"], CustomIndex)