import numpy as np
import pandas as pd
import pytest
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def _make_multiindex_df(n=100, seed=0):
    rng = np.random.RandomState(seed)
    data = {
        ("A", "1"): rng.rand(n),
        ("A", "2"): rng.rand(n),
        ("B", "1"): rng.rand(n),
        ("B", "2"): rng.rand(n),
    }
    return pd.DataFrame(data)


def test_pairplot_multiindex_does_not_raise_keyerror():
    df = _make_multiindex_df()
    try:
        sns.pairplot(df)
    except KeyError as e:
        pytest.fail(f"pairplot raised KeyError on MultiIndex DataFrame: {e}")


def test_pairplot_multiindex_returns_pairgrid():
    df = _make_multiindex_df()
    grid = sns.pairplot(df)
    assert isinstance(grid, sns.PairGrid)


def test_pairplot_multiindex_axes_shape():
    df = _make_multiindex_df()
    grid = sns.pairplot(df)
    assert grid.axes.shape == (4, 4)


def test_pairplot_multiindex_with_hue():
    df = _make_multiindex_df()
    df[("C", "hue")] = np.random.RandomState(1).choice(["x", "y"], size=len(df))
    try:
        grid = sns.pairplot(df, hue=("C", "hue"))
    except KeyError as e:
        pytest.fail(f"pairplot with hue raised KeyError: {e}")
    assert isinstance(grid, sns.PairGrid)


def test_pairplot_multiindex_with_vars_subset():
    df = _make_multiindex_df()
    vars_ = [("A", "1"), ("B", "2")]
    try:
        grid = sns.pairplot(df, vars=vars_)
    except KeyError as e:
        pytest.fail(f"pairplot with vars subset raised KeyError: {e}")
    assert grid.axes.shape == (2, 2)


def test_pairplot_multiindex_with_x_vars_y_vars():
    df = _make_multiindex_df()
    x_vars = [("A", "1"), ("A", "2")]
    y_vars = [("B", "1"), ("B", "2")]
    try:
        grid = sns.pairplot(df, x_vars=x_vars, y_vars=y_vars)
    except KeyError as e:
        pytest.fail(f"pairplot with x_vars/y_vars raised KeyError: {e}")
    assert grid.axes.shape == (2, 2)


def test_pairplot_multiindex_diag_kind_hist():
    df = _make_multiindex_df()
    try:
        grid = sns.pairplot(df, diag_kind="hist")
    except KeyError as e:
        pytest.fail(f"pairplot diag_kind='hist' raised KeyError: {e}")
    assert isinstance(grid, sns.PairGrid)


def test_pairplot_multiindex_diag_kind_kde():
    df = _make_multiindex_df()
    try:
        grid = sns.pairplot(df, diag_kind="kde")
    except KeyError as e:
        pytest.fail(f"pairplot diag_kind='kde' raised KeyError: {e}")
    assert isinstance(grid, sns.PairGrid)


def test_pairplot_multiindex_diag_kind_none():
    df = _make_multiindex_df()
    try:
        grid = sns.pairplot(df, diag_kind=None)
    except KeyError as e:
        pytest.fail(f"pairplot diag_kind=None raised KeyError: {e}")
    assert isinstance(grid, sns.PairGrid)


def test_pairplot_multiindex_corner_true():
    df = _make_multiindex_df()
    try:
        grid = sns.pairplot(df, corner=True)
    except KeyError as e:
        pytest.fail(f"pairplot corner=True raised KeyError: {e}")
    assert isinstance(grid, sns.PairGrid)


def test_pairplot_multiindex_kind_reg():
    df = _make_multiindex_df()
    try:
        grid = sns.pairplot(df, kind="reg")
    except KeyError as e:
        pytest.fail(f"pairplot kind='reg' raised KeyError: {e}")
    assert isinstance(grid, sns.PairGrid)


def test_pairplot_multiindex_kind_scatter():
    df = _make_multiindex_df()
    try:
        grid = sns.pairplot(df, kind="scatter")
    except KeyError as e:
        pytest.fail(f"pairplot kind='scatter' raised KeyError: {e}")
    assert isinstance(grid, sns.PairGrid)


def test_pairplot_multiindex_dropna_true():
    df = _make_multiindex_df()
    df.iloc[0, 0] = np.nan
    try:
        grid = sns.pairplot(df, dropna=True)
    except KeyError as e:
        pytest.fail(f"pairplot dropna=True raised KeyError: {e}")
    assert isinstance(grid, sns.PairGrid)


def test_pairplot_multiindex_dropna_false():
    df = _make_multiindex_df()
    df.iloc[0, 0] = np.nan
    try:
        grid = sns.pairplot(df, dropna=False)
    except KeyError as e:
        pytest.fail(f"pairplot dropna=False raised KeyError: {e}")
    assert isinstance(grid, sns.PairGrid)


def test_pairplot_multiindex_three_level_columns():
    rng = np.random.RandomState(2)
    data = {
        ("A", "1", "x"): rng.rand(50),
        ("A", "2", "y"): rng.rand(50),
        ("B", "1", "x"): rng.rand(50),
        ("B", "2", "y"): rng.rand(50),
    }
    df = pd.DataFrame(data)
    try:
        grid = sns.pairplot(df)
    except KeyError as e:
        pytest.fail(f"pairplot with 3-level MultiIndex raised KeyError: {e}")
    assert grid.axes.shape == (4, 4)


def test_pairplot_multiindex_single_level_columns_workaround_equivalent():
    df = _make_multiindex_df()
    df_flat = df.copy()
    df_flat.columns = ["".join(col) for col in df_flat.columns]
    grid = sns.pairplot(df_flat)
    assert isinstance(grid, sns.PairGrid)


def test_pairplot_multiindex_axes_labels_not_missing():
    df = _make_multiindex_df()
    try:
        grid = sns.pairplot(df)
    except KeyError as e:
        pytest.fail(f"pairplot raised KeyError: {e}")
    for ax in grid.axes.flat:
        assert ax is not None


def test_pairplot_multiindex_with_height_aspect():
    df = _make_multiindex_df()
    try:
        grid = sns.pairplot(df, height=2.0, aspect=1.0)
    except KeyError as e:
        pytest.fail(f"pairplot with height/aspect raised KeyError: {e}")
    assert isinstance(grid, sns.PairGrid)


def test_pairplot_multiindex_with_markers():
    df = _make_multiindex_df()
    df[("C", "hue")] = np.random.RandomState(3).choice(["x", "y"], size=len(df))
    try:
        grid = sns.pairplot(df, hue=("C", "hue"), markers=["o", "s"])
    except KeyError as e:
        pytest.fail(f"pairplot with markers raised KeyError: {e}")
    assert isinstance(grid, sns.PairGrid)
