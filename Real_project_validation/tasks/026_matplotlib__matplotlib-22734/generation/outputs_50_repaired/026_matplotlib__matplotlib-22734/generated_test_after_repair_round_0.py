import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def test_tripcolor_clim():
    """Test that tripcolor respects clim with default shading (flat)."""
    np.random.seed(19680801)
    a, b, c = np.random.rand(10), np.random.rand(10), np.random.rand(10)
    fig, ax = plt.subplots()
    clim = (0.25, 0.75)
    collection = ax.tripcolor(a, b, c, clim=clim)
    norm = collection.norm
    assert (norm.vmin, norm.vmax) == clim, \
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
    assert (norm.vmin, norm.vmax) == clim, \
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
    from matplotlib.colors import Normalize
    np.random.seed(19680801)
    a, b, c = np.random.rand(10), np.random.rand(10), np.random.rand(10)
    fig, ax = plt.subplots()
    norm = Normalize(vmin=0.3, vmax=0.7)
    collection = ax.tripcolor(a, b, c, norm=norm)
    assert collection.norm is norm, "The norm object should be the same as passed"
    assert norm.vmin == 0.3 and norm.vmax == 0.7, \
        f"Expected vmin=0.3, vmax=0.7, got vmin={norm.vmin}, vmax={norm.vmax}"
    plt.close(fig)


def test_tripcolor_norm_gouraud():
    """Test that tripcolor respects an explicit norm with gouraud shading."""
    from matplotlib.colors import Normalize
    np.random.seed(19680801)
    a, b, c = np.random.rand(10), np.random.rand(10), np.random.rand(10)
    fig, ax = plt.subplots()
    norm = Normalize(vmin=0.2, vmax=0.8)
    collection = ax.tripcolor(a, b, c, norm=norm, shading='gouraud')
    assert collection.norm is norm, "The norm object should be the same as passed"
    assert norm.vmin == 0.2 and norm.vmax == 0.8, \
        f"Expected vmin=0.2, vmax=0.8, got vmin={norm.vmin}, vmax={norm.vmax}"
    plt.close(fig)