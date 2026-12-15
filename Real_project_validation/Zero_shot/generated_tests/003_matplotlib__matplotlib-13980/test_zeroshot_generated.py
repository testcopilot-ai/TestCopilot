import numpy as np
import matplotlib.pyplot as plt
from matplotlib.testing.decorators import check_figures_equal


def test_polar_autoscale_bottom_zero():
    """
    Test that polar plot autoscaling sets the radial minimum to zero
    when data is positive, not a negative value.
    """
    np.random.seed(42)
    npoints = 1000
    theta = 2 * np.pi * np.random.random(npoints)
    r = np.random.random(npoints)

    fig, ax = plt.subplots(subplot_kw={'projection': 'polar'})
    ax.plot(theta, r, 'o', markersize=1)
    ylim = ax.get_ylim()
    assert ylim[0] == 0, f"Expected bottom ylim=0, got {ylim[0]}"


def test_polar_autoscale_bottom_zero_with_offset():
    """
    Test that polar plot autoscaling sets the radial minimum to zero
    even when data has a small positive offset from zero.
    """
    ax = plt.figure().add_subplot(projection='polar')
    ax.plot(np.arange(10), np.arange(10) + 0.01)
    assert ax.get_ylim()[0] == 0


def test_polar_autoscale_bottom_zero_negative_data():
    """
    Test that polar plot autoscaling does not set negative radial limits
    when data contains negative values (which should be clipped).
    """
    np.random.seed(42)
    theta = np.linspace(0, 2*np.pi, 100)
    r = np.random.uniform(-0.5, 1.0, 100)
    fig, ax = plt.subplots(subplot_kw={'projection': 'polar'})
    ax.plot(theta, r)
    ylim = ax.get_ylim()
    assert ylim[0] == 0, f"Expected bottom ylim=0, got {ylim[0]}"


def test_polar_autoscale_bottom_zero_single_point():
    """
    Test that polar plot autoscaling sets radial minimum to zero
    for a single data point.
    """
    fig, ax = plt.subplots(subplot_kw={'projection': 'polar'})
    ax.plot(0, 0.5, 'o')
    ylim = ax.get_ylim()
    assert ylim[0] == 0, f"Expected bottom ylim=0, got {ylim[0]}"


def test_polar_autoscale_bottom_zero_constant_radius():
    """
    Test that polar plot autoscaling sets radial minimum to zero
    when all data points have the same radius.
    """
    fig, ax = plt.subplots(subplot_kw={'projection': 'polar'})
    theta = np.linspace(0, 2*np.pi, 50)
    r = np.ones_like(theta) * 0.5
    ax.plot(theta, r)
    ylim = ax.get_ylim()
    assert ylim[0] == 0, f"Expected bottom ylim=0, got {ylim[0]}"


def test_polar_autoscale_bottom_zero_large_data():
    """
    Test that polar plot autoscaling sets radial minimum to zero
    for a large dataset (10,000 points).
    """
    np.random.seed(42)
    npoints = 10000
    theta = 2 * np.pi * np.random.random(npoints)
    r = np.random.random(npoints)

    fig, ax = plt.subplots(subplot_kw={'projection': 'polar'})
    ax.plot(theta, r, 'o', markersize=1)
    ylim = ax.get_ylim()
    assert ylim[0] == 0, f"Expected bottom ylim=0, got {ylim[0]}"


def test_polar_autoscale_bottom_zero_after_clear():
    """
    Test that after clearing and replotting, the radial minimum is still zero.
    """
    fig, ax = plt.subplots(subplot_kw={'projection': 'polar'})
    ax.plot([0, np.pi/2], [0.2, 0.8])
    ax.clear()
    ax.plot([0, np.pi/2], [0.3, 0.7])
    ylim = ax.get_ylim()
    assert ylim[0] == 0, f"Expected bottom ylim=0, got {ylim[0]}"


def test_polar_autoscale_bottom_zero_with_negative_theta():
    """
    Test that polar plot autoscaling sets radial minimum to zero
    even when theta values are negative.
    """
    fig, ax = plt.subplots(subplot_kw={'projection': 'polar'})
    theta = np.linspace(-np.pi, np.pi, 100)
    r = np.abs(np.sin(theta)) + 0.1
    ax.plot(theta, r)
    ylim = ax.get_ylim()
    assert ylim[0] == 0, f"Expected bottom ylim=0, got {ylim[0]}"


def test_polar_autoscale_bottom_zero_with_manual_limits():
    """
    Test that setting manual limits after autoscaling does not break
    the zero bottom behavior.
    """
    fig, ax = plt.subplots(subplot_kw={'projection': 'polar'})
    ax.plot([0, np.pi/2], [0.2, 0.8])
    ax.set_ylim(bottom=0)
    ylim = ax.get_ylim()
    assert ylim[0] == 0, f"Expected bottom ylim=0, got {ylim[0]}"


def test_polar_autoscale_bottom_zero_with_shared_axes():
    """
    Test that polar plot autoscaling sets radial minimum to zero
    when axes are shared.
    """
    fig, (ax1, ax2) = plt.subplots(
        1, 2, subplot_kw={'projection': 'polar'}, sharey=True
    )
    ax1.plot([0, np.pi/2], [0.2, 0.8])
    ax2.plot([np.pi, 3*np.pi/2], [0.3, 0.7])
    ylim1 = ax1.get_ylim()
    ylim2 = ax2.get_ylim()
    assert ylim1[0] == 0, f"Expected bottom ylim=0 for ax1, got {ylim1[0]}"
    assert ylim2[0] == 0, f"Expected bottom ylim=0 for ax2, got {ylim2[0]}"