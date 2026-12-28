import matplotlib.pyplot as plt
import pytest


def test_legend_ncol_backward_compatibility():
    """Test that both ncol and ncols work for legend."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label="test")
    
    # Test with ncol (old spelling)
    leg1 = ax.legend(ncol=2)
    assert leg1._ncols == 2, "ncol=2 should set _ncols to 2"
    
    # Test with ncols (new spelling)
    leg2 = ax.legend(ncols=3)
    assert leg2._ncols == 3, "ncols=3 should set _ncols to 3"
    
    # Test that ncols takes precedence when both are given
    leg3 = ax.legend(ncol=1, ncols=4)
    assert leg3._ncols == 4, "ncols should take precedence over ncol"


def test_legend_ncol_default():
    """Test default ncols value."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label="test")
    
    leg = ax.legend()
    assert leg._ncols == 1, "Default ncols should be 1"


def test_legend_ncol_single_handle():
    """Test that ncols is forced to 1 when there's only one handle."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label="test")
    
    # Even if we specify ncols=2, with only one handle it should be 1
    leg = ax.legend(ncols=2)
    assert leg._ncols == 1, "With single handle, ncols should be forced to 1"


def test_legend_ncol_multiple_handles():
    """Test ncols with multiple handles."""
    fig, ax = plt.subplots()
    for i in range(4):
        ax.plot([0, 1], [0, i], label=f"line{i}")
    
    leg = ax.legend(ncols=2)
    assert leg._ncols == 2, "ncols=2 should work with multiple handles"


def test_legend_ncol_setter():
    """Test set_ncols method."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label="test")
    
    leg = ax.legend()
    assert leg._ncols == 1, "Default ncols should be 1"
    
    leg.set_ncols(3)
    assert leg._ncols == 3, "set_ncols should update _ncols"


def test_subplots_ncols():
    """Test that subplots accepts ncols (not ncol)."""
    fig, axs = plt.subplots(ncols=2)
    assert len(axs) == 2, "subplots(ncols=2) should create 2 axes"


def test_subplots_nrows():
    """Test that subplots accepts nrows (not nrow)."""
    fig, axs = plt.subplots(nrows=3)
    assert len(axs) == 3, "subplots(nrows=3) should create 3 axes"


def test_legend_ncol_consistency():
    """Test consistency between ncol and ncols in legend."""
    fig, ax = plt.subplots()
    for i in range(6):
        ax.plot([0, 1], [0, i], label=f"line{i}")
    
    # Both should produce the same number of columns
    leg1 = ax.legend(ncol=3)
    leg2 = ax.legend(ncols=3)
    
    assert leg1._ncols == leg2._ncols, "ncol and ncols should produce same result"


def test_legend_ncol_visual_output():
    """Test that ncol and ncols produce same visual output."""
    fig1, ax1 = plt.subplots()
    fig2, ax2 = plt.subplots()
    
    for i in range(4):
        ax1.plot([0, 1], [0, i], label=f"line{i}")
        ax2.plot([0, 1], [0, i], label=f"line{i}")
    
    leg1 = ax1.legend(ncol=2)
    leg2 = ax2.legend(ncols=2)
    
    # Both legends should have the same number of columns
    assert leg1._ncols == leg2._ncols, "Visual output should be identical"