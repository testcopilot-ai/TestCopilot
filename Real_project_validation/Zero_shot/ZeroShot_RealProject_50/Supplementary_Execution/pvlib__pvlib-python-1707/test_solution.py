import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from pandas.testing import assert_series_equal

from pvlib import iam


def test_physical_n1_aoi_gt_90_returns_zero_scalar():
    result = iam.physical(aoi=100, n=1)
    assert result == 0


def test_physical_n1_aoi_gt_90_returns_zero_array():
    aoi = np.array([0, 22.5, 45, 67.5, 90, 100, np.nan])
    expected = np.array([1, 1, 1, 1, 0, 0, np.nan])
    result = iam.physical(aoi, n=1, L=0)
    assert_allclose(result, expected, equal_nan=True)


def test_physical_n1_aoi_gt_90_returns_zero_series():
    aoi = pd.Series([0, 22.5, 45, 67.5, 90, 100, np.nan])
    expected = pd.Series([1, 1, 1, 1, 0, 0, np.nan])
    result = iam.physical(aoi, n=1, L=0)
    assert_series_equal(result, expected)