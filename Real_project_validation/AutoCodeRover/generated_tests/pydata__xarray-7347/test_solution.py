import pytest
import xarray as xr
import pandas as pd
import numpy as np


def test_assign_coords_preserves_unupdated_coord_index():
    ds = xr.Dataset(
        {"var": ("x", [1, 2, 3])},
        coords={"x": [10, 20, 30], "y": ("x", [100, 200, 300])}
    )
    # assign_coords should preserve the index of 'y' which is not updated
    result = ds.assign_coords(x=[10, 20, 30])
    assert result.x.index is ds.x.index, "x index should be preserved"
    assert result.y.index is ds.y.index, "y index should be preserved"


def test_assign_coords_does_not_reset_unrelated_coord_index():
    ds = xr.Dataset(
        {"var": ("x", [1, 2, 3])},
        coords={"x": [10, 20, 30], "y": ("x", [100, 200, 300])}
    )
    # assign_coords with a new coordinate should not reset existing index
    result = ds.assign_coords(z=("x", [1, 2, 3]))
    assert result.x.index is ds.x.index, "x index should be preserved"
    assert result.y.index is ds.y.index, "y index should be preserved"


def test_assign_coords_preserves_index_after_dropping_multi_coord():
    midx = pd.MultiIndex.from_product([["a", "b"], [1, 2]], names=["level1", "level2"])
    ds = xr.Dataset(
        {"var": ("x", [1, 2, 3, 4])},
        coords={"x": midx}
    )
    # assign_coords should preserve the index of remaining coordinates
    result = ds.assign_coords(x=[10, 20, 30, 40])
    assert result.x.index is not ds.x.index, "x index should be new"
    # The original multi-index is gone, but other coords should be fine
    assert "level1" not in result.coords, "level1 should be dropped"
    assert "level2" not in result.coords, "level2 should be dropped"


def test_assign_coords_preserves_index_when_adding_new_coord():
    ds = xr.Dataset(
        {"var": ("x", [1, 2, 3])},
        coords={"x": [10, 20, 30]}
    )
    # assign_coords with a new coordinate should not reset existing index
    result = ds.assign_coords(y=("x", [100, 200, 300]))
    assert result.x.index is ds.x.index, "x index should be preserved"


def test_assign_coords_preserves_index_after_partial_update():
    ds = xr.Dataset(
        {"var": ("x", [1, 2, 3])},
        coords={"x": [10, 20, 30], "y": ("x", [100, 200, 300])}
    )
    # assign_coords updating only one coordinate should preserve the other
    result = ds.assign_coords(x=[40, 50, 60])
    assert result.y.index is ds.y.index, "y index should be preserved"
    assert result.x.index is not ds.x.index, "x index should be new"


def test_assign_coords_preserves_index_with_multiindex():
    midx = pd.MultiIndex.from_product([["a", "b"], [1, 2]], names=["level1", "level2"])
    ds = xr.Dataset(
        {"var": ("x", [1, 2, 3, 4])},
        coords={"x": midx}
    )
    # assign_coords should preserve the index of the multi-index coordinate
    result = ds.assign_coords(x=[10, 20, 30, 40])
    assert result.x.index is not ds.x.index, "x index should be new"
    # The multi-index should be dropped
    assert "level1" not in result.coords, "level1 should be dropped"
    assert "level2" not in result.coords, "level2 should be dropped"


def test_assign_coords_preserves_index_when_not_changing_coords():
    ds = xr.Dataset(
        {"var": ("x", [1, 2, 3])},
        coords={"x": [10, 20, 30], "y": ("x", [100, 200, 300])}
    )
    # assign_coords with no changes should preserve all indices
    result = ds.assign_coords()
    assert result.x.index is ds.x.index, "x index should be preserved"
    assert result.y.index is ds.y.index, "y index should be preserved"
