import numpy as np
import matplotlib.pyplot as plt
from matplotlib.testing.decorators import check_figures_equal


def test_tripcolor_clim():
    """Test that tripcolor respects the clim argument."""
    np.random.seed(19680801)
    a, b, c = np.random.rand(10), np.random.rand(10), np.random.rand(10)

    fig, ax = plt.subplots()
    clim = (0.25, 0.75)
    collection = ax.tripcolor(a, b, c, clim=clim)
    norm = collection.norm
    assert (norm.vmin, norm.vmax) == clim, \
        f"Expected clim {clim}, but got vmin={norm.vmin}, vmax={norm.vmax}"


def test_tripcolor_clim_gouraud():
    """Test that tripcolor with shading='gouraud' respects clim."""
    np.random.seed(19680801)
    a, b, c = np.random.rand(10), np.random.rand(10), np.random.rand(10)

    fig, ax = plt.subplots()
    clim = (0.25, 0.75)
    collection = ax.tripcolor(a, b, c, clim=clim, shading='gouraud')
    norm = collection.norm
    assert (norm.vmin, norm.vmax) == clim, \
        f"Expected clim {clim}, but got vmin={norm.vmin}, vmax={norm.vmax}"


def test_tripcolor_clim_default_norm():
    """Test that tripcolor with clim and default norm=None creates norm from clim."""
    np.random.seed(19680801)
    a, b, c = np.random.rand(10), np.random.rand(10), np.random.rand(10)

    fig, ax = plt.subplots()
    clim = (0.25, 0.75)
    collection = ax.tripcolor(a, b, c, clim=clim, norm=None)
    norm = collection.norm
    assert (norm.vmin, norm.vmax) == clim, \
        f"Expected clim {clim}, but got vmin={norm.vmin}, vmax={norm.vmax}"


def test_tripcolor_clim_outside_data_range():
    """Test that tripcolor clips colors to clim range when data is outside."""
    np.random.seed(19680801)
    a, b = np.random.rand(10), np.random.rand(10)
    # Create data with values outside the clim range
    c = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])

    fig, ax = plt.subplots()
    clim = (0.25, 0.75)
    collection = ax.tripcolor(a, b, c, clim=clim)
    norm = collection.norm
    assert (norm.vmin, norm.vmax) == clim, \
        f"Expected clim {clim}, but got vmin={norm.vmin}, vmax={norm.vmax}"
    # Verify that the array values are mapped correctly (clipped)
    # Values below vmin should map to 0, above vmax to 1
    mapped = norm(c)
    assert mapped[0] == 0.0, f"Expected mapped[0] to be 0.0, got {mapped[0]}"
    assert mapped[-1] == 1.0, f"Expected mapped[-1] to be 1.0, got {mapped[-1]}"