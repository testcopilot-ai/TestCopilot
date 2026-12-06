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