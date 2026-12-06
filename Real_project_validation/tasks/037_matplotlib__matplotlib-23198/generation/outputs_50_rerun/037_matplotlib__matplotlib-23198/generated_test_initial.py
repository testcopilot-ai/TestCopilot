import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend import Legend


def test_legend_ncol_keyword():
    """Test that legend() accepts ncol keyword argument (old spelling)."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label='test')
    leg = ax.legend(ncol=2)
    assert leg is not None
    # In the buggy version, _ncols attribute may not exist; check _ncol instead
    # But the fix should make _ncols available
    assert hasattr(leg, '_ncols'), "Legend should have _ncols attribute"
    assert leg._ncols == 2, f"Expected _ncols=2, got {leg._ncols}"


def test_legend_ncols_keyword():
    """Test that legend() accepts ncols keyword argument (new spelling)."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label='test')
    leg = ax.legend(ncols=3)
    assert leg is not None
    assert hasattr(leg, '_ncols'), "Legend should have _ncols attribute"
    assert leg._ncols == 3, f"Expected _ncols=3, got {leg._ncols}"


def test_legend_ncol_ncols_both():
    """Test that when both ncol and ncols are given, ncols takes precedence."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label='test')
    leg = ax.legend(ncol=1, ncols=4)
    assert leg is not None
    assert hasattr(leg, '_ncols'), "Legend should have _ncols attribute"
    assert leg._ncols == 4, f"Expected _ncols=4 (ncols takes precedence), got {leg._ncols}"


def test_legend_default_ncols():
    """Test that legend() defaults to 1 column when no ncol/ncols given."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label='test')
    leg = ax.legend()
    assert leg is not None
    assert hasattr(leg, '_ncols'), "Legend should have _ncols attribute"
    assert leg._ncols == 1, f"Expected default _ncols=1, got {leg._ncols}"


def test_legend_ncols_attribute():
    """Test that _ncols attribute exists and reflects ncol=2."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label='test')
    leg = ax.legend(ncol=2)
    assert hasattr(leg, '_ncols'), "Legend should have _ncols attribute"
    assert leg._ncols == 2, f"Expected _ncols=2, got {leg._ncols}"


def test_figure_legend_ncol():
    """Test that fig.legend() accepts ncol keyword argument."""
    fig = plt.figure()
    fig.legend(['a', 'b', 'c'], ncol=2)
    # No assertion needed beyond no exception


def test_figure_legend_ncols():
    """Test that fig.legend() accepts ncols keyword argument."""
    fig = plt.figure()
    fig.legend(['a', 'b', 'c'], ncols=3)
    # No assertion needed beyond no exception


def test_legend_ncols_layout():
    """Test that ncols=3 actually creates 3 columns in the legend."""
    fig, ax = plt.subplots()
    labels = ['a', 'b', 'c', 'd', 'e', 'f']
    for i, label in enumerate(labels):
        ax.plot([0, 1], [0, 1], label=label)
    leg = ax.legend(ncols=3)
    assert leg is not None
    assert hasattr(leg, '_ncols'), "Legend should have _ncols attribute"
    assert leg._ncols == 3, f"Expected _ncols=3, got {leg._ncols}"


def test_legend_set_ncols():
    """Test that set_ncols method exists and updates the number of columns."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label='test')
    leg = ax.legend(ncol=2)
    assert hasattr(leg, 'set_ncols'), "Legend should have set_ncols method"
    leg.set_ncols(4)
    assert leg._ncols == 4, f"Expected _ncols=4 after set_ncols, got {leg._ncols}"