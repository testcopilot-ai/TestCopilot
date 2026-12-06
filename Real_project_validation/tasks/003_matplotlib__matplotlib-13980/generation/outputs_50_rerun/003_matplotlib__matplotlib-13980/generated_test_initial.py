import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def test_polar_rlim_zero():
    """Test that polar plot radial limit starts at 0 by default."""
    ax = plt.figure().add_subplot(projection='polar')
    ax.plot(np.arange(10), np.arange(10) + .01)
    assert ax.get_ylim()[0] == 0, \
        f"Expected bottom radial limit to be 0, but got {ax.get_ylim()[0]}"

def test_polar_rlim_zero_small_positive():
    """Test that polar plot with small positive data has bottom limit 0."""
    ax = plt.figure().add_subplot(projection='polar')
    ax.plot(np.arange(10), np.arange(10) * 0.001 + 0.001)
    assert ax.get_ylim()[0] == 0, \
        f"Expected bottom radial limit to be 0, but got {ax.get_ylim()[0]}"

def test_polar_rlim_zero_positive_range():
    """Test that polar plot with positive non-zero data has bottom limit 0."""
    ax = plt.figure().add_subplot(projection='polar')
    ax.plot(np.arange(10), np.arange(10) * 0.1 + 0.5)
    assert ax.get_ylim()[0] == 0, \
        f"Expected bottom radial limit to be 0, but got {ax.get_ylim()[0]}"

def test_polar_rlim_zero_includes_zero():
    """Test that polar plot with data including zero has bottom limit 0."""
    ax = plt.figure().add_subplot(projection='polar')
    ax.plot(np.arange(10), np.array([0, 0.5, 1.0, 0.2, 0.8, 0.3, 0.6, 0.1, 0.9, 0.4]))
    assert ax.get_ylim()[0] == 0, \
        f"Expected bottom radial limit to be 0, but got {ax.get_ylim()[0]}"

def test_polar_rlim_zero_near_zero():
    """Test that polar plot with data near zero has bottom limit 0."""
    ax = plt.figure().add_subplot(projection='polar')
    ax.plot(np.arange(10), np.arange(10) * 0.0001 + 0.001)
    assert ax.get_ylim()[0] == 0, \
        f"Expected bottom radial limit to be 0, but got {ax.get_ylim()[0]}"

def test_polar_rlim_zero_all_zero():
    """Test that polar plot with all zero data has bottom limit 0."""
    ax = plt.figure().add_subplot(projection='polar')
    ax.plot(np.arange(10), np.zeros(10))
    assert ax.get_ylim()[0] == 0, \
        f"Expected bottom radial limit to be 0, but got {ax.get_ylim()[0]}"

def test_polar_rlim_zero_single_point():
    """Test that polar plot with single data point has bottom limit 0."""
    ax = plt.figure().add_subplot(projection='polar')
    ax.plot([0], [0.5])
    assert ax.get_ylim()[0] == 0, \
        f"Expected bottom radial limit to be 0, but got {ax.get_ylim()[0]}"

def test_polar_rlim_zero_random_data():
    """Test that polar plot with random positive data has bottom limit 0."""
    np.random.seed(42)
    npoints = 10000
    theta = 2 * np.pi * np.random.random(npoints)
    r = np.random.random(npoints)
    ax = plt.figure().add_subplot(projection='polar')
    ax.plot(theta, r, 'o', markersize=1)
    assert ax.get_ylim()[0] == 0, \
        f"Expected bottom radial limit to be 0, but got {ax.get_ylim()[0]}"