import numpy as np
import matplotlib.pyplot as plt
from numpy.testing import assert_array_almost_equal


def test_all_nan():
    x = np.array([[np.nan, np.nan], [np.nan, np.nan]])
    result = plt.contour(x)
    assert result.levels is not None
    assert np.all(np.isfinite(result.levels))
    assert len(result.levels) > 0


def test_partial_nan():
    x = np.array([[1.0, np.nan], [np.nan, 2.0]])
    result = plt.contour(x)
    assert result.levels is not None
    assert np.all(np.isfinite(result.levels))
    assert len(result.levels) > 0


def test_all_inf():
    x = np.array([[np.inf, np.inf], [np.inf, np.inf]])
    result = plt.contour(x)
    assert result.levels is not None
    assert np.all(np.isfinite(result.levels))
    assert len(result.levels) > 0


def test_all_masked():
    x = np.ma.MaskedArray(np.ones((2, 2)), mask=np.ones((2, 2)))
    result = plt.contour(x)
    assert result.levels is not None
    assert np.all(np.isfinite(result.levels))
    assert len(result.levels) > 0


def test_all_nan_with_levels():
    x = np.array([[np.nan, np.nan], [np.nan, np.nan]])
    result = plt.contour(x, levels=[0.0, 0.5, 1.0])
    assert result.levels is not None
    assert np.all(np.isfinite(result.levels))
    assert len(result.levels) > 0


def test_all_nan_logscale():
    x = np.array([[np.nan, np.nan], [np.nan, np.nan]])
    result = plt.contour(x, norm=plt.matplotlib.colors.LogNorm())
    assert result.levels is not None
    assert np.all(np.isfinite(result.levels))
    assert len(result.levels) > 0


def test_all_nan_contourf():
    x = np.array([[np.nan, np.nan], [np.nan, np.nan]])
    result = plt.contourf(x)
    assert result.levels is not None
    assert np.all(np.isfinite(result.levels))
    assert len(result.levels) > 0