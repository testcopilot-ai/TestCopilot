import pytest
import xarray as xr
from xarray.core.indexes import PandasIndex


class CustomIndex(PandasIndex):
    pass


def test_assign_coords_preserves_custom_index():
    """Test that assign_coords preserves custom index on other coordinates."""
    ds = (
        xr.Dataset(coords={"x": [1, 2, 3]})
        .drop_indexes("x")
        .set_xindex("x", CustomIndex)
    )
    actual = ds.assign_coords(y=[4, 5, 6])
    assert isinstance(actual.xindexes["x"], CustomIndex), (
        "assign_coords should preserve custom index on 'x'"
    )


def test_assign_coords_preserves_custom_index_with_new_coord():
    """Test that assign_coords preserves custom index when adding a new coordinate."""
    ds = (
        xr.Dataset(coords={"x": [1, 2, 3]})
        .drop_indexes("x")
        .set_xindex("x", CustomIndex)
    )
    actual = ds.assign_coords(z=[7, 8, 9])
    assert isinstance(actual.xindexes["x"], CustomIndex), (
        "assign_coords should preserve custom index on 'x' when adding 'z'"
    )


def test_assign_coords_preserves_custom_index_with_overwrite():
    """Test that assign_coords preserves custom index when overwriting a different coordinate."""
    ds = (
        xr.Dataset(coords={"x": [1, 2, 3], "y": ("x", [4, 5, 6])})
        .drop_indexes("x")
        .set_xindex("x", CustomIndex)
    )
    actual = ds.assign_coords(y=[7, 8, 9])
    assert isinstance(actual.xindexes["x"], CustomIndex), (
        "assign_coords should preserve custom index on 'x' when overwriting 'y'"
    )


def test_assign_coords_preserves_custom_index_with_multiple_coords():
    """Test that assign_coords preserves custom index when assigning multiple coordinates."""
    ds = (
        xr.Dataset(coords={"x": [1, 2, 3]})
        .drop_indexes("x")
        .set_xindex("x", CustomIndex)
    )
    actual = ds.assign_coords(y=[4, 5, 6], z=[7, 8, 9])
    assert isinstance(actual.xindexes["x"], CustomIndex), (
        "assign_coords should preserve custom index on 'x' when assigning multiple coords"
    )


def test_assign_coords_preserves_custom_index_with_dataarray():
    """Test that assign_coords preserves custom index when assigning a DataArray."""
    ds = (
        xr.Dataset(coords={"x": [1, 2, 3]})
        .drop_indexes("x")
        .set_xindex("x", CustomIndex)
    )
    da = xr.DataArray([4, 5, 6], dims="x", coords={"x": [1, 2, 3]})
    actual = ds.assign_coords(y=da)
    assert isinstance(actual.xindexes["x"], CustomIndex), (
        "assign_coords should preserve custom index on 'x' when assigning a DataArray"
    )


def test_assign_coords_preserves_custom_index_with_multiindex():
    """Test that assign_coords preserves custom index when dealing with multi-index."""
    ds = (
        xr.Dataset(coords={"x": [1, 2, 3]})
        .drop_indexes("x")
        .set_xindex("x", CustomIndex)
    )
    # Create a multi-index coordinate
    midx = xr.MultiIndex.from_product([["a", "b"], [1, 2]], names=("level_1", "level_2"))
    ds_multi = xr.Dataset(coords={"x": midx})
    actual = ds.assign_coords(y=ds_multi.x)
    assert isinstance(actual.xindexes["x"], CustomIndex), (
        "assign_coords should preserve custom index on 'x' when assigning multi-index coord"
    )


def test_assign_coords_preserves_default_index():
    """Test that assign_coords preserves default pandas index (should still work)."""
    ds = xr.Dataset(coords={"x": [1, 2, 3]})
    actual = ds.assign_coords(y=[4, 5, 6])
    assert isinstance(actual.xindexes["x"], PandasIndex), (
        "assign_coords should preserve default PandasIndex on 'x'"
    )