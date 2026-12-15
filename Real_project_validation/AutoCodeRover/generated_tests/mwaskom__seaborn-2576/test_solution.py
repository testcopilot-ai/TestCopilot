import pytest
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


@pytest.fixture
def sample_data():
    return pd.DataFrame({
        'x': [1, 2, 3, 1, 2, 3],
        'y': [4, 5, 2, 400, 500, 200],
        't': [1, 1, 1, 2, 2, 2]
    })


@pytest.fixture
def tips_data():
    return sns.load_dataset('tips')


def test_lmplot_sharey_false_individual_scales(sample_data):
    """Test that sharey=False allows different y-axis limits for each column."""
    g = sns.lmplot(data=sample_data, x='x', y='y', col='t', sharey=False)
    ylims = [ax.get_ylim() for ax in g.axes.flat]
    # The two groups have very different y ranges (4-5 vs 200-500)
    # So ylims should be different if sharey=False works
    assert not np.allclose(ylims[0], ylims[1], rtol=0.1), \
        "sharey=False should produce different y-axis limits for groups with different y ranges"


def test_lmplot_sharey_false_with_sharex_false(sample_data):
    """Test that sharey=False works when sharex=False is also specified."""
    g = sns.lmplot(data=sample_data, x='x', y='y', col='t', sharex=False, sharey=False)
    ylims = [ax.get_ylim() for ax in g.axes.flat]
    assert not np.allclose(ylims[0], ylims[1], rtol=0.1), \
        "sharey=False with sharex=False should produce different y-axis limits"


def test_lmplot_sharey_false_ylim_differences(sample_data):
    """Test that y-axis limits reflect the actual data range when sharey=False."""
    g = sns.lmplot(data=sample_data, x='x', y='y', col='t', sharey=False)
    for i, ax in enumerate(g.axes.flat):
        group_data = sample_data[sample_data['t'] == i + 1]['y']
        ylim = ax.get_ylim()
        # The y-axis should contain the data points for that group
        assert ylim[0] <= group_data.min() <= ylim[1], \
            f"y-axis for group {i+1} should contain its data minimum"
        assert ylim[0] <= group_data.max() <= ylim[1], \
            f"y-axis for group {i+1} should contain its data maximum"


def test_lmplot_sharey_true_shared_ylim(sample_data):
    """Test that sharey=True (default) shares y-axis limits across columns."""
    g = sns.lmplot(data=sample_data, x='x', y='y', col='t', sharey=True)
    ylims = [ax.get_ylim() for ax in g.axes.flat]
    assert np.allclose(ylims[0], ylims[1], rtol=0.01), \
        "sharey=True should produce same y-axis limits for all columns"


def test_lmplot_accepts_xlim_parameter(tips_data):
    """Test that lmplot accepts xlim parameter and applies it correctly."""
    g = sns.lmplot(x="total_bill", y="tip", col="smoker", data=tips_data, truncate=False, xlim=(0, 80))
    for ax in g.axes.flat:
        xlim = ax.get_xlim()
        assert xlim[0] == 0, f"xlim lower bound should be 0, got {xlim[0]}"
        assert xlim[1] == 80, f"xlim upper bound should be 80, got {xlim[1]}"


def test_lmplot_xlim_affects_regression_line(tips_data):
    """Test that xlim parameter affects the extent of the regression line."""
    g = sns.lmplot(x="total_bill", y="tip", col="smoker", data=tips_data, truncate=False, xlim=(0, 80))
    for ax in g.axes.flat:
        lines = ax.get_lines()
        # Find the regression line (usually the first line)
        reg_line = lines[0]
        xdata = reg_line.get_xdata()
        assert xdata[0] == 0, f"Regression line should start at x=0, got {xdata[0]}"
        assert xdata[-1] == 80, f"Regression line should end at x=80, got {xdata[-1]}"


def test_lmplot_xlim_without_truncate(tips_data):
    """Test that xlim works with truncate=True (default)."""
    g = sns.lmplot(x="total_bill", y="tip", col="smoker", data=tips_data, xlim=(0, 80))
    for ax in g.axes.flat:
        xlim = ax.get_xlim()
        assert xlim[0] == 0, f"xlim lower bound should be 0, got {xlim[0]}"
        assert xlim[1] == 80, f"xlim upper bound should be 80, got {xlim[1]}"


def test_lmplot_sharey_false_with_xlim(sample_data):
    """Test that sharey=False and xlim work together."""
    g = sns.lmplot(data=sample_data, x='x', y='y', col='t', sharey=False, xlim=(0, 5))
    ylims = [ax.get_ylim() for ax in g.axes.flat]
    assert not np.allclose(ylims[0], ylims[1], rtol=0.1), \
        "sharey=False with xlim should produce different y-axis limits"
    for ax in g.axes.flat:
        xlim = ax.get_xlim()
        assert xlim[0] == 0, f"xlim lower bound should be 0, got {xlim[0]}"
        assert xlim[1] == 5, f"xlim upper bound should be 5, got {xlim[1]}"
