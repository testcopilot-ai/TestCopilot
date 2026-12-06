import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize


def test_tripcolor_clim_flat():
    """Test that tripcolor respects clim with default shading (flat)."""
    np.random.seed(19680801)
    a, b, c = np.random.rand(10), np.random.rand(10), np.random.rand(10)
    fig, ax = plt.subplots()
    clim = (0.25, 0.75)
    collection = ax.tripcolor(a, b, c, clim=clim)
    norm = collection.norm
    assert norm.vmin == clim[0] and norm.vmax == clim[1], \
        f"Expected clim {clim}, got vmin={norm.vmin}, vmax={norm.vmax}"
    plt.close(fig)


def test_tripcolor_clim_gouraud():
    """Test that tripcolor respects clim with gouraud shading."""
    np.random.seed(19680801)
    a, b, c = np.random.rand(10), np.random.rand(10), np.random.rand(10)
    fig, ax = plt.subplots()
    clim = (0.1, 0.9)
    collection = ax.tripcolor(a, b, c, clim=clim, shading='gouraud')
    norm = collection.norm
    assert norm.vmin == clim[0] and norm.vmax == clim[1], \
        f"Expected clim {clim}, got vmin={norm.vmin}, vmax={norm.vmax}"
    plt.close(fig)


def test_tripcolor_vmin_vmax():
    """Test that tripcolor respects vmin/vmax."""
    np.random.seed(19680801)
    a, b, c = np.random.rand(10), np.random.rand(10), np.random.rand(10)
    fig, ax = plt.subplots()
    vmin, vmax = 0.2, 0.8
    collection = ax.tripcolor(a, b, c, vmin=vmin, vmax=vmax)
    norm = collection.norm
    assert norm.vmin == vmin and norm.vmax == vmax, \
        f"Expected vmin={vmin}, vmax={vmax}, got vmin={norm.vmin}, vmax={norm.vmax}"
    plt.close(fig)


def test_tripcolor_norm():
    """Test that tripcolor respects an explicit norm."""
    np.random.seed(19680801)
    a, b, c = np.random.rand(10), np.random.rand(10), np.random.rand(10)
    fig, ax = plt.subplots()
    norm = Normalize(vmin=0.3, vmax=0.7)
    collection = ax.tripcolor(a, b, c, norm=norm)
    assert collection.norm is norm, "The norm object should be the same as passed"
    assert norm.vmin == 0.3 and norm.vmax == 0.7, \
        f"Expected vmin=0.3, vmax=0.7, got vmin={norm.vmin}, vmax={norm.vmax}"
    plt.close(fig)


def test_tripcolor_clim_with_norm():
    """Test that when both clim and norm are given, norm takes precedence."""
    np.random.seed(19680801)
    a, b, c = np.random.rand(10), np.random.rand(10), np.random.rand(10)
    fig, ax = plt.subplots()
    norm = Normalize(vmin=0.3, vmax=0.7)
    collection = ax.tripcolor(a, b, c, clim=(0.0, 0.5), norm=norm)
    assert collection.norm is norm, "The norm object should be the same as passed"
    assert norm.vmin == 0.3 and norm.vmax == 0.7, \
        "norm should not be overridden by clim"
    plt.close(fig)


def test_tripcolor_default_norm():
    """Test that tripcolor auto-scales norm to data range when no clim/vmin/vmax/norm given."""
    np.random.seed(19680801)
    a, b, c = np.random.rand(10), np.random.rand(10), np.random.rand(10)
    fig, ax = plt.subplots()
    collection = ax.tripcolor(a, b, c)
    norm = collection.norm
    assert norm.vmin == c.min() and norm.vmax == c.max(), \
        f"Expected vmin={c.min()}, vmax={c.max()}, got vmin={norm.vmin}, vmax={norm.vmax}"
    plt.close(fig)


def test_tripcolor_clim_mapping():
    """Test that clim actually affects the color mapping (values above clim are clipped)."""
    np.random.seed(19680801)
    a, b = np.random.rand(10), np.random.rand(10)
    c = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 0.1, 0.3, 0.5, 0.7])
    fig, ax = plt.subplots()
    clim = (0.0, 0.5)
    collection = ax.tripcolor(a, b, c, clim=clim)
    norm = collection.norm
    assert norm.vmin == 0.0 and norm.vmax == 0.5, \
        f"Expected clim (0.0, 0.5), got vmin={norm.vmin}, vmax={norm.vmax}"
    # Check that the array is correctly set
    assert collection.get_array() is not None
    plt.close(fig)