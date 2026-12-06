import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def test_polar_rlim_zero():
    """Test that polar plot radial limit starts at 0 by default."""
    ax = plt.figure().add_subplot(projection='polar')
    ax.plot(np.arange(10), np.arange(10) + .01)
    # Force autoscaling to ensure limits are computed
    ax.autoscale_view()
    assert ax.get_ylim()[0] == 0, \
        f"Expected bottom radial limit to be 0, but got {ax.get_ylim()[0]}"