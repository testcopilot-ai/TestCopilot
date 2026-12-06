import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def test_legend_ncol_keyword():
    """Test that legend() accepts ncol keyword argument (old spelling)."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label='test')
    leg = ax.legend(ncol=2)
    assert leg is not None
    assert hasattr(leg, '_ncols'), "Legend should have _ncols attribute"
    assert leg._ncols == 2, f"Expected _ncols=2, got {leg._ncols}"


def test_legend_default_ncols():
    """Test that legend() defaults to 1 column when no ncol/ncols given."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label='test')
    leg = ax.legend()
    assert leg is not None
    assert hasattr(leg, '_ncols'), "Legend should have _ncols attribute"
    assert leg._ncols == 1, f"Expected default _ncols=1, got {leg._ncols}"


def test_figure_legend_ncol():
    """Test that fig.legend() accepts ncol keyword argument."""
    fig = plt.figure()
    leg = fig.legend(['a', 'b', 'c'], ncol=2)
    assert leg is not None
    assert hasattr(leg, '_ncols'), "Legend should have _ncols attribute"
    assert leg._ncols == 2, f"Expected _ncols=2, got {leg._ncols}"


def test_legend_set_ncols():
    """Test that set_ncols method exists and updates the number of columns."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label='test')
    leg = ax.legend(ncol=2)
    assert hasattr(leg, 'set_ncols'), "Legend should have set_ncols method"
    leg.set_ncols(4)
    assert leg._ncols == 4, f"Expected _ncols=4 after set_ncols, got {leg._ncols}"