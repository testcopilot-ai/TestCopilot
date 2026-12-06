import numpy as np
import pandas as pd
import xarray as xr
from xarray.core.indexes import PandasIndex


class TestAssignCoordsCustomIndex:
    def test_assign_coords_preserves_custom_index(self):
        class CustomIndex(PandasIndex):
            pass

        ds = (
            xr.Dataset(coords={"x": [1, 2, 3]})
            .drop_indexes("x")
            .set_xindex("x", CustomIndex)
        )
        actual = ds.assign_coords(y=("x", [10, 20, 30]))
        assert isinstance(actual.xindexes["x"], CustomIndex), (
            "Custom index on 'x' was reset after assign_coords with a new coordinate 'y'"
        )

    def test_assign_coords_empty_dict_preserves_custom_index(self):
        class CustomIndex(PandasIndex):
            pass

        ds = (
            xr.Dataset(coords={"x": [1, 2, 3]})
            .drop_indexes("x")
            .set_xindex("x", CustomIndex)
        )
        actual = ds.assign_coords()
        assert isinstance(actual.xindexes["x"], CustomIndex), (
            "Custom index on 'x' was reset after assign_coords() with no arguments"
        )

    def test_assign_coords_updating_coord_itself_replaces_index(self):
        class CustomIndex(PandasIndex):
            pass

        ds = (
            xr.Dataset(coords={"x": [1, 2, 3]})
            .drop_indexes("x")
            .set_xindex("x", CustomIndex)
        )
        actual = ds.assign_coords(x=[4, 5, 6])
        assert not isinstance(actual.xindexes["x"], CustomIndex), (
            "Index on 'x' should be replaced when updating the coordinate itself"
        )

    def test_assign_coords_preserves_custom_index_when_updating_other_coord(self):
        class CustomIndex(PandasIndex):
            pass

        ds = (
            xr.Dataset(coords={"x": [1, 2, 3], "y": [4, 5, 6]})
            .drop_indexes("x")
            .set_xindex("x", CustomIndex)
        )
        actual = ds.assign_coords(y=("x", [10, 20, 30]))
        assert isinstance(actual.xindexes["x"], CustomIndex), (
            "Custom index on 'x' was reset after assign_coords that updates 'y'"
        )

    def test_assign_coords_preserves_custom_index_when_updating_scalar_coord(self):
        class CustomIndex(PandasIndex):
            pass

        ds = (
            xr.Dataset(coords={"x": [1, 2, 3], "scalar": 0})
            .drop_indexes("x")
            .set_xindex("x", CustomIndex)
        )
        actual = ds.assign_coords(scalar=1)
        assert isinstance(actual.xindexes["x"], CustomIndex), (
            "Custom index on 'x' was reset after assign_coords updating a scalar coordinate"
        )