import numpy as np
import matplotlib.pyplot as plt
import pytest
from matplotlib.contour import QuadContourSet

def test_contour_all_nans_2d():
    """Test that contour with all NaN values does not crash."""
    x = np.array([[np.nan, np.nan], [np.nan, np.nan]])
    try:
        cs = plt.contour(x)
        plt.close('all')
    except AssertionError:
        pytest.fail("contour with all NaNs raised AssertionError")
    except Exception as e:
        pytest.fail(f"contour with all NaNs raised unexpected exception: {e}")

def test_contour_all_nans_3d():
    """Test that contour with all NaN values in 3D array does not crash."""
    x = np.full((3, 3), np.nan)
    try:
        cs = plt.contour(x)
        plt.close('all')
    except AssertionError:
        pytest.fail("contour with all NaNs raised AssertionError")
    except Exception as e:
        pytest.fail(f"contour with all NaNs raised unexpected exception: {e}")

def test_contour_all_nans_with_levels():
    """Test that contour with all NaN values and explicit levels does not crash."""
    x = np.array([[np.nan, np.nan], [np.nan, np.nan]])
    try:
        cs = plt.contour(x, levels=[0.5, 1.0])
        plt.close('all')
    except AssertionError:
        pytest.fail("contour with all NaNs and levels raised AssertionError")
    except Exception as e:
        pytest.fail(f"contour with all NaNs and levels raised unexpected exception: {e}")

def test_contour_all_nans_with_extend():
    """Test that contour with all NaN values and extend option does not crash."""
    x = np.array([[np.nan, np.nan], [np.nan, np.nan]])
    try:
        cs = plt.contour(x, extend='both')
        plt.close('all')
    except AssertionError:
        pytest.fail("contour with all NaNs and extend raised AssertionError")
    except Exception as e:
        pytest.fail(f"contour with all NaNs and extend raised unexpected exception: {e}")

def test_contour_all_nans_large():
    """Test that contour with large all-NaN array does not crash."""
    x = np.full((100, 100), np.nan)
    try:
        cs = plt.contour(x)
        plt.close('all')
    except AssertionError:
        pytest.fail("contour with large all-NaN array raised AssertionError")
    except Exception as e:
        pytest.fail(f"contour with large all-NaN array raised unexpected exception: {e}")

def test_contour_all_nans_returns_quadcontourset():
    """Test that contour with all NaNs returns a QuadContourSet object."""
    x = np.array([[np.nan, np.nan], [np.nan, np.nan]])
    cs = plt.contour(x)
    plt.close('all')
    assert isinstance(cs, QuadContourSet), "contour with all NaNs should return QuadContourSet"

def test_contour_all_nans_no_warnings():
    """Test that contour with all NaNs does not produce warnings (optional)."""
    import warnings
    x = np.array([[np.nan, np.nan], [np.nan, np.nan]])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        cs = plt.contour(x)
        plt.close('all')
        # We expect some warnings about NaN values, but no assertion errors
        # This test just ensures no crash
