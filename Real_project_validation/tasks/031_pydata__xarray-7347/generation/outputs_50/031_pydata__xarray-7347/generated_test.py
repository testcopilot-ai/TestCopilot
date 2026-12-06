import numpy as np
import pandas as pd
import xarray as xr
from xarray.core.indexes import PandasIndex
from xarray.tests import assert_equal


class TestAssignCoordsCustomIndex:
    def test_assign_coords_preserves_custom_index(self):
        # Scenario 5: assign_coords with a new coordinate not touching the existing dimension coord
        class CustomIndex(PandasIndex):
            pass

        ds = (
            xr.Dataset(coords={"x": [1, 2, 3]})
            .drop_indexes("x")
            .set_xindex("x", CustomIndex)
        )
        actual = ds.assign_coords(y=[4, 5, 6])
        assert isinstance(actual.xindexes["x"], CustomIndex), (
            "Custom index on 'x' was reset to default PandasIndex after assign_coords"
        )

    def test_assign_coords_empty_dict_preserves_custom_index(self):
        # Scenario 6: assign_coords with empty dict should not change anything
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

    def test_assign_coords_preserves_custom_index_when_updating_other_coord(self):
        # Scenario 1: assign_coords adds a new coordinate sharing the same dimension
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

    def test_assign_coords_updating_coord_itself_replaces_index(self):
        # Scenario 2: updating the coordinate itself should replace its index
        class CustomIndex(PandasIndex):
            pass

        ds = (
            xr.Dataset(coords={"x": [1, 2, 3]})
            .drop_indexes("x")
            .set_xindex("x", CustomIndex)
        )
        actual = ds.assign_coords(x=[4, 5, 6])
        # The index on 'x' should now be a default PandasIndex (not CustomIndex)
        assert not isinstance(actual.xindexes["x"], CustomIndex), (
            "Index on 'x' should be replaced when updating the coordinate itself"
        )

    def test_assign_coords_with_dataarray_preserves_other_custom_index(self):
        # Scenario 4: assign_coords with a DataArray that has its own index
        class CustomIndex(PandasIndex):
            pass

        ds = (
            xr.Dataset(coords={"x": [1, 2, 3]})
            .drop_indexes("x")
            .set_xindex("x", CustomIndex)
        )
        da = xr.DataArray([10, 20, 30], dims="x", coords={"x": [1, 2, 3]})
        actual = ds.assign_coords(y=da)
        # The index on 'x' should remain CustomIndex (since we didn't update 'x')
        assert isinstance(actual.xindexes["x"], CustomIndex), (
            "Custom index on 'x' was reset after assign_coords with a DataArray"
        )

    def test_assign_coords_preserves_multiindex(self):
        # Scenario 3: assign_coords should preserve a multi-index
        ds = xr.Dataset(coords={"x": [1, 2, 3], "y": [4, 5, 6]})
        ds = ds.set_index(z=["x", "y"])
        actual = ds.assign_coords(w=[7, 8, 9])
        assert isinstance(actual.xindexes["z"], pd.MultiIndex), (
            "Multi-index on 'z' was flattened after assign_coords"
        )

    def test_assign_coords_preserves_custom_index_when_dropping_coord(self):
        # Scenario 7: dropping a coordinate should not reset other custom indexes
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
        # Scenario 8: updating a scalar coordinate should not reset dimension coord index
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