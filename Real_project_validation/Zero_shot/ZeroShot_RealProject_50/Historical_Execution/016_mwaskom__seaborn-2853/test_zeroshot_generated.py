import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from seaborn import regression as lm


@pytest.fixture
def df():
    np.random.seed(42)
    return pd.DataFrame({
        "x": np.random.uniform(0, 10, 100),
        "y": np.random.uniform(0, 10, 100),
    })


def test_x_estimator_error_bars_inherit_alpha(df):
    """Test that x_estimator error bars inherit alpha from scatter_kws."""
    alpha = 0.3
    f, ax = plt.subplots()
    ax = lm.regplot(
        x="x", y="y", data=df,
        x_bins=5, fit_reg=False,
        scatter_kws={"alpha": alpha}
    )
    # Check that all lines (error bars) have the correct alpha
    for line in ax.lines:
        assert line.get_alpha() == alpha, (
            f"Expected alpha={alpha}, got {line.get_alpha()}"
        )
    plt.close(f)


def test_x_estimator_error_bars_default_alpha(df):
    """Test that x_estimator error bars are opaque when no alpha is given."""
    f, ax = plt.subplots()
    ax = lm.regplot(
        x="x", y="y", data=df,
        x_bins=5, fit_reg=False,
    )
    # When no alpha is specified, error bars should be opaque (alpha=None)
    for line in ax.lines:
        assert line.get_alpha() is None, (
            f"Expected alpha=None (opaque), got {line.get_alpha()}"
        )
    plt.close(f)


def test_x_estimator_error_bars_alpha_not_overwritten_by_color(df):
    """Test that alpha is preserved even when color is also specified."""
    alpha = 0.5
    color = "red"
    f, ax = plt.subplots()
    ax = lm.regplot(
        x="x", y="y", data=df,
        x_bins=5, fit_reg=False,
        scatter_kws={"alpha": alpha, "color": color}
    )
    for line in ax.lines:
        assert line.get_alpha() == alpha, (
            f"Expected alpha={alpha}, got {line.get_alpha()}"
        )
    plt.close(f)