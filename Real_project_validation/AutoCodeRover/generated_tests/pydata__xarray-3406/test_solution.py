import numpy as np
import pytest
import xarray as xr


def standardize(x):
    return (x - x.mean()) / x.std()


@pytest.fixture
def dataset_with_nan_group():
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
    return ds


def test_groupby_apply_with_nan_does_not_raise_index_error(dataset_with_nan_group):
    """Test that groupby().apply() on variable with NaNs does not raise IndexError."""
    try:
        result = dataset_with_nan_group.groupby("id").apply(standardize)
    except IndexError:
        pytest.fail("groupby().apply() raised IndexError unexpectedly!")


def test_groupby_apply_with_nan_returns_dataset(dataset_with_nan_group):
    """Test that groupby().apply() with NaNs returns a Dataset."""
    result = dataset_with_nan_group.groupby("id").apply(standardize)
    assert isinstance(result, xr.Dataset)


def test_groupby_apply_with_nan_has_correct_dimensions(dataset_with_nan_group):
    """Test that the result has the same dimensions as the original dataset."""
    result = dataset_with_nan_group.groupby("id").apply(standardize)
    assert result.dims == dataset_with_nan_group.dims


def test_groupby_apply_with_nan_excludes_nan_group(dataset_with_nan_group):
    """Test that the NaN group is excluded from the result."""
    result = dataset_with_nan_group.groupby("id").apply(standardize)
    # The NaN group should not be present in the result
    assert not np.isnan(result["id"].values).any()


def test_groupby_apply_with_nan_has_correct_coordinates(dataset_with_nan_group):
    """Test that the result has the same coordinates as the original dataset."""
    result = dataset_with_nan_group.groupby("id").apply(standardize)
    for coord_name in dataset_with_nan_group.coords:
        assert coord_name in result.coords


def test_groupby_apply_with_nan_standardizes_correctly(dataset_with_nan_group):
    """Test that the standardization is applied correctly for non-NaN groups."""
    result = dataset_with_nan_group.groupby("id").apply(standardize)
    # Check that the variable has mean ~0 and std ~1 for each group (excluding NaN)
    for group_id in np.unique(dataset_with_nan_group["id"].values):
        if np.isnan(group_id):
            continue
        mask = dataset_with_nan_group["id"].values == group_id
        group_data = result["variable"].values[mask]
        assert np.allclose(group_data.mean(), 0, atol=1e-10)
        assert np.allclose(group_data.std(), 1, atol=1e-10)


def test_groupby_apply_with_nan_does_not_affect_other_groups(dataset_with_nan_group):
    """Test that the presence of NaN group does not affect other groups."""
    result = dataset_with_nan_group.groupby("id").apply(standardize)
    # Check that the variable values for non-NaN groups are standardized
    for group_id in np.unique(dataset_with_nan_group["id"].values):
        if np.isnan(group_id):
            continue
        mask = dataset_with_nan_group["id"].values == group_id
        original_group = dataset_with_nan_group["variable"].values[mask]
        expected = (original_group - original_group.mean()) / original_group.std()
        assert np.allclose(result["variable"].values[mask], expected)
