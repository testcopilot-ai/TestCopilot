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
    # The buggy version may set a negative bottom limit (e.g., -0.05)
    # due to margin addition and sticky edge handling.
    # The fix ensures that sticky edges (like r=0) prevent the margin
    # from pushing the limit below zero.
    assert ax.get_ylim()[0] == 0, \
        f"Expected bottom radial limit to be 0, but got {ax.get_ylim()[0]}"