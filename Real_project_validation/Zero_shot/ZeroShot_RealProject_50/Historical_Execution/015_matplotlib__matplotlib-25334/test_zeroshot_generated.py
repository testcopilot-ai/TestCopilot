import numpy as np
import matplotlib.pyplot as plt
from numpy.testing import assert_array_almost_equal

def test_contour_all_nan_does_not_crash():
    """Test that contour with all NaN values does not crash and returns valid levels."""
    x = np.array([[np.nan, np.nan], [np.nan, np.nan]])
    # This should not raise an assertion error or crash
    cs = plt.contour(x)
    # Check that levels are finite and reasonable
    assert np.all(np.isfinite(cs.levels))
    assert len(cs.levels) > 0

def test_contour_all_nan_levels():
    """Test that contour with all NaN returns expected levels."""
    x = np.array([[np.nan, np.nan], [np.nan, np.nan]])
    cs = plt.contour(x)
    # Expected levels from the reference test
    expected_levels = np.array([-1e-13, -7.5e-14, -5e-14, -2.4e-14, 0.0,
                                2.4e-14, 5e-14, 7.5e-14, 1e-13])
    assert_array_almost_equal(cs.levels, expected_levels)

def test_contour_all_nan_zmin_zmax():
    """Test that zmin and zmax are properly set for all-NaN data."""
    x = np.array([[np.nan, np.nan], [np.nan, np.nan]])
    cs = plt.contour(x)
    # zmin and zmax should be finite (not NaN)
    assert np.isfinite(cs.zmin)
    assert np.isfinite(cs.zmax)
    # zmin should be <= zmax
    assert cs.zmin <= cs.zmax

def test_contour_partial_nan():
    """Test that contour with some NaN values still works."""
    x = np.array([[1.0, np.nan], [np.nan, 2.0]])
    cs = plt.contour(x)
    assert np.all(np.isfinite(cs.levels))
    assert len(cs.levels) > 0

def test_contour_all_nan_with_levels():
    """Test that contour with all NaN and explicit levels works."""
    x = np.array([[np.nan, np.nan], [np.nan, np.nan]])
    levels = [0.0, 0.5, 1.0]
    cs = plt.contour(x, levels=levels)
    assert_array_almost_equal(cs.levels, levels)