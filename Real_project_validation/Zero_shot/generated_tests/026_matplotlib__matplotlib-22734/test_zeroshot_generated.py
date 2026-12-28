import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize


def test_tripcolor_clim_ignored():
    """Test that tripcolor respects clim parameter."""
    np.random.seed(19680801)
    x = np.random.rand(100)
    y = np.random.rand(100)
    z = np.random.rand(100)
    
    fig, ax = plt.subplots()
    clim = (0.2, 0.6)
    collection = ax.tripcolor(x, y, z, clim=clim)
    
    # Check that the norm's vmin and vmax match the clim values
    assert collection.norm.vmin == clim[0], f"Expected vmin={clim[0]}, got {collection.norm.vmin}"
    assert collection.norm.vmax == clim[1], f"Expected vmax={clim[1]}, got {collection.norm.vmax}"
    
    plt.close(fig)


def test_tripcolor_clim_with_gouraud():
    """Test that tripcolor respects clim with gouraud shading."""
    np.random.seed(19680801)
    x = np.random.rand(50)
    y = np.random.rand(50)
    z = np.random.rand(50)
    
    fig, ax = plt.subplots()
    clim = (0.3, 0.7)
    collection = ax.tripcolor(x, y, z, shading='gouraud', clim=clim)
    
    assert collection.norm.vmin == clim[0], f"Expected vmin={clim[0]}, got {collection.norm.vmin}"
    assert collection.norm.vmax == clim[1], f"Expected vmax={clim[1]}, got {collection.norm.vmax}"
    
    plt.close(fig)


def test_tripcolor_clim_with_facecolors():
    """Test that tripcolor respects clim when using facecolors."""
    np.random.seed(19680801)
    x = np.random.rand(50)
    y = np.random.rand(50)
    triangles = np.random.randint(0, 50, size=(30, 3))
    facecolors = np.random.rand(30)
    
    fig, ax = plt.subplots()
    clim = (0.1, 0.9)
    collection = ax.tripcolor(x, y, triangles, facecolors=facecolors, clim=clim)
    
    assert collection.norm.vmin == clim[0], f"Expected vmin={clim[0]}, got {collection.norm.vmin}"
    assert collection.norm.vmax == clim[1], f"Expected vmax={clim[1]}, got {collection.norm.vmax}"
    
    plt.close(fig)


def test_tripcolor_clim_with_vmin_vmax():
    """Test that vmin/vmax override clim when both are specified."""
    np.random.seed(19680801)
    x = np.random.rand(100)
    y = np.random.rand(100)
    z = np.random.rand(100)
    
    fig, ax = plt.subplots()
    clim = (0.2, 0.8)
    vmin, vmax = 0.3, 0.7
    collection = ax.tripcolor(x, y, z, clim=clim, vmin=vmin, vmax=vmax)
    
    # vmin/vmax should take precedence over clim
    assert collection.norm.vmin == vmin, f"Expected vmin={vmin}, got {collection.norm.vmin}"
    assert collection.norm.vmax == vmax, f"Expected vmax={vmax}, got {collection.norm.vmax}"
    
    plt.close(fig)


def test_tripcolor_clim_with_norm():
    """Test that norm overrides clim when both are specified."""
    np.random.seed(19680801)
    x = np.random.rand(100)
    y = np.random.rand(100)
    z = np.random.rand(100)
    
    fig, ax = plt.subplots()
    norm = Normalize(vmin=0.4, vmax=0.6)
    clim = (0.2, 0.8)
    collection = ax.tripcolor(x, y, z, norm=norm, clim=clim)
    
    # norm should take precedence over clim
    assert collection.norm.vmin == 0.4, f"Expected vmin=0.4, got {collection.norm.vmin}"
    assert collection.norm.vmax == 0.6, f"Expected vmax=0.6, got {collection.norm.vmax}"
    
    plt.close(fig)


def test_tripcolor_clim_default():
    """Test that without clim, vmin/vmax are set from data."""
    np.random.seed(19680801)
    x = np.random.rand(100)
    y = np.random.rand(100)
    z = np.random.rand(100)
    
    fig, ax = plt.subplots()
    collection = ax.tripcolor(x, y, z)
    
    # Without clim, vmin/vmax should be data min/max
    assert collection.norm.vmin == z.min(), f"Expected vmin={z.min()}, got {collection.norm.vmin}"
    assert collection.norm.vmax == z.max(), f"Expected vmax={z.max()}, got {collection.norm.vmax}"
    
    plt.close(fig)