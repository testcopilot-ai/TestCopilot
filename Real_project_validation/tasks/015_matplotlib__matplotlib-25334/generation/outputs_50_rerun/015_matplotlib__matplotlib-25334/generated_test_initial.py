import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from numpy.testing import assert_array_almost_equal


def test_all_nan():
    """Test that plt.contour with all NaN values does not raise an assertion error."""
    x = np.array([[np.nan, np.nan], [np.nan, np.nan]])
    cs = plt.contour(x)
    assert cs is not None
    assert len(cs.levels) > 0
    assert np.all(np.isfinite(cs.levels))


def test_partial_nan():
    """Test that plt.contour with some NaN values works correctly."""
    x = np.array([[1.0, np.nan], [np.nan, 2.0]])
    cs = plt.contour(x)
    assert cs is not None
    assert len(cs.levels) > 0
    assert np.all(np.isfinite(cs.levels))


def test_all_masked():
    """Test that plt.contour with all masked values does not raise an assertion error."""
    x = np.ma.masked_all((2, 2))
    cs = plt.contour(x)
    assert cs is not None
    assert len(cs.levels) > 0
    assert np.all(np.isfinite(cs.levels))


def test_all_inf():
    """Test that plt.contour with all Inf values does not raise an assertion error."""
    x = np.array([[np.inf, np.inf], [np.inf, np.inf]])
    cs = plt.contour(x)
    assert cs is not None
    assert len(cs.levels) > 0
    assert np.all(np.isfinite(cs.levels))


def test_all_neg_inf():
    """Test that plt.contour with all -Inf values does not raise an assertion error."""
    x = np.array([[-np.inf, -np.inf], [-np.inf, -np.inf]])
    cs = plt.contour(x)
    assert cs is not None
    assert len(cs.levels) > 0
    assert np.all(np.isfinite(cs.levels))


def test_all_nan_levels():
    """Test that plt.contour with all NaN values returns expected levels."""
    x = np.array([[np.nan, np.nan], [np.nan, np.nan]])
    cs = plt.contour(x)
    expected_levels = np.array([-1e-13, -7.5e-14, -5e-14, -2.4e-14, 0.0,
                                2.4e-14, 5e-14, 7.5e-14, 1e-13])
    assert_array_almost_equal(cs.levels, expected_levels)


def test_all_nan_no_exception():
    """Test that plt.contour with all NaN values completes without exception."""
    x = np.array([[np.nan, np.nan], [np.nan, np.nan]])
    try:
        plt.contour(x)
    except Exception as e:
        raise AssertionError(f"Unexpected exception raised: {e}")


def test_all_nan_returns_contour():
    """Test that plt.contour with all NaN values returns a valid contour object."""
    x = np.array([[np.nan, np.nan], [np.nan, np.nan]])
    cs = plt.contour(x)
    assert cs is not None
    assert hasattr(cs, 'levels')
    assert len(cs.levels) > 0