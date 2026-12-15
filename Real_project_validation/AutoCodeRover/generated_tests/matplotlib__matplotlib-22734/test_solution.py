import numpy as np
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation, TriAnalyzer
from matplotlib.colors import Normalize
import pytest

@pytest.fixture
def random_triangulation():
    np.random.seed(42)
    x = np.random.rand(100)
    y = np.random.rand(100)
    z = np.random.rand(100)
    return x, y, z

def test_tripcolor_clim_affects_colorbar_range(random_triangulation):
    x, y, z = random_triangulation
    fig, ax = plt.subplots()
    tcf = ax.tripcolor(x, y, z, clim=(0, 0.5))
    fig.canvas.draw()
    # Check that the colorbar range is set correctly
    assert tcf.get_clim() == (0, 0.5), f"Expected clim (0, 0.5), got {tcf.get_clim()}"
    plt.close(fig)

def test_tripcolor_clim_affects_norm_vmin_vmax(random_triangulation):
    x, y, z = random_triangulation
    fig, ax = plt.subplots()
    tcf = ax.tripcolor(x, y, z, clim=(0.2, 0.8))
    fig.canvas.draw()
    norm = tcf.norm
    assert norm.vmin == 0.2, f"Expected norm.vmin=0.2, got {norm.vmin}"
    assert norm.vmax == 0.8, f"Expected norm.vmax=0.8, got {norm.vmax}"
    plt.close(fig)

def test_tripcolor_clim_overrides_vmin_vmax(random_triangulation):
    x, y, z = random_triangulation
    fig, ax = plt.subplots()
    tcf = ax.tripcolor(x, y, z, vmin=0.1, vmax=0.9, clim=(0.3, 0.7))
    fig.canvas.draw()
    norm = tcf.norm
    assert norm.vmin == 0.3, f"Expected norm.vmin=0.3 (clim overrides vmin), got {norm.vmin}"
    assert norm.vmax == 0.7, f"Expected norm.vmax=0.7 (clim overrides vmax), got {norm.vmax}"
    plt.close(fig)

def test_tripcolor_clim_with_explicit_norm(random_triangulation):
    x, y, z = random_triangulation
    fig, ax = plt.subplots()
    norm = Normalize(vmin=0.1, vmax=0.9)
    tcf = ax.tripcolor(x, y, z, norm=norm, clim=(0.2, 0.6))
    fig.canvas.draw()
    # clim should override the norm's vmin/vmax
    assert tcf.norm.vmin == 0.2, f"Expected norm.vmin=0.2 (clim overrides norm), got {tcf.norm.vmin}"
    assert tcf.norm.vmax == 0.6, f"Expected norm.vmax=0.6 (clim overrides norm), got {tcf.norm.vmax}"
    plt.close(fig)

def test_tripcolor_clim_affects_colorbar_ticks(random_triangulation):
    x, y, z = random_triangulation
    fig, ax = plt.subplots()
    tcf = ax.tripcolor(x, y, z, clim=(0.25, 0.75))
    fig.canvas.draw()
    cb = fig.colorbar(tcf, ax=ax)
    fig.canvas.draw()
    # The colorbar should have ticks within the clim range
    tick_values = cb.get_ticks()
    assert all(0.25 <= t <= 0.75 for t in tick_values), (
        f"Colorbar ticks {tick_values} should be within clim (0.25, 0.75)"
    )
    plt.close(fig)

def test_tripcolor_clim_with_triangulation_object(random_triangulation):
    x, y, z = random_triangulation
    fig, ax = plt.subplots()
    triang = Triangulation(x, y)
    tcf = ax.tripcolor(triang, z, clim=(0.1, 0.4))
    fig.canvas.draw()
    assert tcf.get_clim() == (0.1, 0.4), f"Expected clim (0.1, 0.4), got {tcf.get_clim()}"
    plt.close(fig)

def test_tripcolor_clim_does_not_affect_other_plots(random_triangulation):
    x, y, z = random_triangulation
    fig, (ax1, ax2) = plt.subplots(1, 2)
    tcf1 = ax1.tripcolor(x, y, z, clim=(0, 0.5))
    tcf2 = ax2.tripcolor(x, y, z)  # no clim
    fig.canvas.draw()
    assert tcf1.get_clim() == (0, 0.5), f"Expected clim (0, 0.5), got {tcf1.get_clim()}"
    # Second plot should have default clim based on data range
    assert tcf2.get_clim() != (0, 0.5), "Second plot should not have the same clim"
    plt.close(fig)
