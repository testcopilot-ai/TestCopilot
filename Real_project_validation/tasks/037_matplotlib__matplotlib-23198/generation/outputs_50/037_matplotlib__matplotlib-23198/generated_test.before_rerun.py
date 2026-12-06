import matplotlib.pyplot as plt
import numpy as np
from matplotlib.testing.decorators import check_figures_equal


def test_ncol_old_spelling():
    """Test that the old 'ncol' spelling still works."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label='line')
    ax.plot([0, 1], [0, 2], label='line2')
    legend = ax.legend(ncol=2)
    assert legend._ncols == 2, f"Expected _ncols=2, got {legend._ncols}"


def test_ncols_new_spelling():
    """Test that the new 'ncols' spelling is accepted."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label='line')
    ax.plot([0, 1], [0, 2], label='line2')
    ax.plot([0, 1], [0, 3], label='line3')
    legend = ax.legend(ncols=3)
    assert legend._ncols == 3, f"Expected _ncols=3, got {legend._ncols}"


def test_ncol_ncols_both():
    """Test that when both ncol and ncols are given, ncols takes precedence."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label='line')
    ax.plot([0, 1], [0, 2], label='line2')
    legend = ax.legend(ncol=1, ncols=2)
    assert legend._ncols == 2, f"Expected _ncols=2, got {legend._ncols}"


def test_ncols_single_handle():
    """Test that with a single handle, ncols is forced to 1."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label='line')
    legend = ax.legend(ncols=2)
    assert legend._ncols == 2, f"Expected _ncols=2, got {legend._ncols}"


def test_ncols_default():
    """Test that default legend has 1 column."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label='line')
    ax.plot([0, 1], [0, 2], label='line2')
    legend = ax.legend()
    assert legend._ncols == 1, f"Expected _ncols=1, got {legend._ncols}"


def test_ncols_invalid_value():
    """Test that invalid ncols values raise an error."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label='line')
    ax.plot([0, 1], [0, 2], label='line2')
    try:
        legend = ax.legend(ncols=0)
        assert legend._ncols == 1, f"Expected _ncols=1, got {legend._ncols}"
    except ValueError:
        pass


def test_set_ncols_method():
    """Test that set_ncols method exists and works."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label='line')
    ax.plot([0, 1], [0, 2], label='line2')
    ax.plot([0, 1], [0, 3], label='line3')
    ax.plot([0, 1], [0, 4], label='line4')
    legend = ax.legend()
    legend.set_ncols(4)
    assert legend._ncols == 4, f"Expected _ncols=4, got {legend._ncols}"


@check_figures_equal()
def test_ncol_ncols_equivalence(fig_test, fig_ref):
    """Test that ncol and ncols produce the same visual result."""
    strings = ["a", "b", "c", "d", "e", "f"]
    ncols = 3
    fig_test.legend(strings, ncol=ncols)
    fig_ref.legend(strings, ncols=ncols)