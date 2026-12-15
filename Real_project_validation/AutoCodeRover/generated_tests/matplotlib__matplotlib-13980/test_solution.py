import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from numpy import radians, random


def test_polar_plot_default_ylim_bottom_is_zero():
    """Test that default ylim bottom is 0 for polar plots with random data."""
    npoints = 10000
    theta = 360 * random.random(npoints)
    r = random.random(npoints)
    
    fig, ax = plt.subplots(subplot_kw=dict(projection='polar'))
    ax.plot(radians(theta), r, 'o', markersize=1)
    
    bottom, top = ax.get_ylim()
    assert bottom == 0, f"Expected bottom ylim to be 0, got {bottom}"


def test_polar_plot_ylim_bottom_not_negative():
    """Test that default ylim bottom is not negative for polar plots."""
    npoints = 10000
    theta = 360 * random.random(npoints)
    r = random.random(npoints)
    
    fig, ax = plt.subplots(subplot_kw=dict(projection='polar'))
    ax.plot(radians(theta), r, 'o', markersize=1)
    
    bottom, top = ax.get_ylim()
    assert bottom >= 0, f"Expected bottom ylim >= 0, got {bottom}"


def test_polar_plot_ylim_bottom_zero_with_small_data():
    """Test that ylim bottom is 0 even with very small r values."""
    npoints = 100
    theta = 360 * random.random(npoints)
    r = 0.001 * random.random(npoints)  # very small values
    
    fig, ax = plt.subplots(subplot_kw=dict(projection='polar'))
    ax.plot(radians(theta), r, 'o', markersize=1)
    
    bottom, top = ax.get_ylim()
    assert bottom == 0, f"Expected bottom ylim to be 0 for small data, got {bottom}"


def test_polar_plot_ylim_bottom_zero_with_large_data():
    """Test that ylim bottom is 0 even with large r values."""
    npoints = 1000
    theta = 360 * random.random(npoints)
    r = 1000 * random.random(npoints)  # large values
    
    fig, ax = plt.subplots(subplot_kw=dict(projection='polar'))
    ax.plot(radians(theta), r, 'o', markersize=1)
    
    bottom, top = ax.get_ylim()
    assert bottom == 0, f"Expected bottom ylim to be 0 for large data, got {bottom}"


def test_polar_plot_ylim_bottom_zero_with_single_point():
    """Test that ylim bottom is 0 even with a single data point."""
    theta = np.array([45.0])
    r = np.array([0.5])
    
    fig, ax = plt.subplots(subplot_kw=dict(projection='polar'))
    ax.plot(radians(theta), r, 'o', markersize=1)
    
    bottom, top = ax.get_ylim()
    assert bottom == 0, f"Expected bottom ylim to be 0 for single point, got {bottom}"


def test_polar_plot_ylim_bottom_zero_with_all_zeros():
    """Test that ylim bottom is 0 when all r values are zero."""
    npoints = 100
    theta = 360 * random.random(npoints)
    r = np.zeros(npoints)
    
    fig, ax = plt.subplots(subplot_kw=dict(projection='polar'))
    ax.plot(radians(theta), r, 'o', markersize=1)
    
    bottom, top = ax.get_ylim()
    assert bottom == 0, f"Expected bottom ylim to be 0 for all zeros, got {bottom}"


def test_polar_plot_ylim_bottom_zero_after_clear():
    """Test that ylim bottom resets to 0 after clearing and replotting."""
    npoints = 10000
    theta = 360 * random.random(npoints)
    r = random.random(npoints)
    
    fig, ax = plt.subplots(subplot_kw=dict(projection='polar'))
    ax.plot(radians(theta), r, 'o', markersize=1)
    ax.clear()
    ax.plot(radians(theta), r, 'o', markersize=1)
    
    bottom, top = ax.get_ylim()
    assert bottom == 0, f"Expected bottom ylim to be 0 after clear, got {bottom}"
