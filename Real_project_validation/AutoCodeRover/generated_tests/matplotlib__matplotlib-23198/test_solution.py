import pytest
import matplotlib.pyplot as plt
from matplotlib.legend import Legend

def test_subplots_ncols_accepts_ncols():
    """Test that subplots accepts 'ncols' keyword argument."""
    fig, axes = plt.subplots(ncols=2)
    assert len(axes) == 2

def test_subplots_nrows_accepts_nrows():
    """Test that subplots accepts 'nrows' keyword argument."""
    fig, axes = plt.subplots(nrows=2)
    assert len(axes) == 2

def test_legend_ncol_accepts_ncol():
    """Test that legend accepts 'ncol' keyword argument."""
    fig, ax = plt.subplots()
    ax.plot([1, 2], [1, 2], label='line')
    leg = ax.legend(ncol=2)
    assert leg._ncol == 2

def test_legend_ncols_should_also_work():
    """Test that legend should also accept 'ncols' (consistency with subplots)."""
    fig, ax = plt.subplots()
    ax.plot([1, 2], [1, 2], label='line')
    leg = ax.legend(ncols=2)
    assert leg._ncol == 2

def test_legend_nrows_should_also_work():
    """Test that legend should also accept 'nrows' (consistency with subplots)."""
    fig, ax = plt.subplots()
    ax.plot([1, 2], [1, 2], label='line')
    leg = ax.legend(nrows=2)
    assert leg._nrow == 2

def test_legend_nrow_accepts_nrow():
    """Test that legend accepts 'nrow' keyword argument."""
    fig, ax = plt.subplots()
    ax.plot([1, 2], [1, 2], label='line')
    leg = ax.legend(nrow=2)
    assert leg._nrow == 2

def test_subplots_ncol_should_also_work():
    """Test that subplots should also accept 'ncol' (consistency with legend)."""
    fig, axes = plt.subplots(ncol=2)
    assert len(axes) == 2

def test_subplots_nrow_should_also_work():
    """Test that subplots should also accept 'nrow' (consistency with legend)."""
    fig, axes = plt.subplots(nrow=2)
    assert len(axes) == 2
