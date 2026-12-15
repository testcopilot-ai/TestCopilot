import pytest
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for testing

def test_pairplot_raises_keyerror_with_multiindex_dataframe():
    """Test that pairplot raises KeyError with MultiIndex DataFrame columns"""
    data = {
        ("A", "1"): np.random.rand(100),
        ("A", "2"): np.random.rand(100),
        ("B", "1"): np.random.rand(100),
        ("B", "2"): np.random.rand(100),
    }
    df = pd.DataFrame(data)
    with pytest.raises(KeyError):
        sns.pairplot(df)

def test_pairplot_works_with_flattened_multiindex_columns():
    """Test that pairplot works after flattening MultiIndex columns"""
    data = {
        ("A", "1"): np.random.rand(100),
        ("A", "2"): np.random.rand(100),
        ("B", "1"): np.random.rand(100),
        ("B", "2"): np.random.rand(100),
    }
    df = pd.DataFrame(data)
    df.columns = ["".join(column) for column in df.columns]
    # Should not raise any exception
    g = sns.pairplot(df)
    assert g is not None

def test_pairplot_raises_keyerror_with_multiindex_and_hue():
    """Test that pairplot raises KeyError with MultiIndex DataFrame and hue parameter"""
    data = {
        ("A", "1"): np.random.rand(100),
        ("A", "2"): np.random.rand(100),
        ("B", "1"): np.random.rand(100),
        ("B", "2"): np.random.rand(100),
    }
    df = pd.DataFrame(data)
    df["hue_col"] = np.random.choice(["X", "Y"], 100)
    with pytest.raises(KeyError):
        sns.pairplot(df, hue="hue_col")

def test_pairplot_raises_keyerror_with_multiindex_and_vars():
    """Test that pairplot raises KeyError with MultiIndex DataFrame and vars parameter"""
    data = {
        ("A", "1"): np.random.rand(100),
        ("A", "2"): np.random.rand(100),
        ("B", "1"): np.random.rand(100),
        ("B", "2"): np.random.rand(100),
    }
    df = pd.DataFrame(data)
    with pytest.raises(KeyError):
        sns.pairplot(df, vars=[("A", "1"), ("B", "2")])

def test_pairplot_raises_keyerror_with_multiindex_and_x_vars_y_vars():
    """Test that pairplot raises KeyError with MultiIndex DataFrame and x_vars/y_vars parameters"""
    data = {
        ("A", "1"): np.random.rand(100),
        ("A", "2"): np.random.rand(100),
        ("B", "1"): np.random.rand(100),
        ("B", "2"): np.random.rand(100),
    }
    df = pd.DataFrame(data)
    with pytest.raises(KeyError):
        sns.pairplot(df, x_vars=[("A", "1")], y_vars=[("B", "2")])

def test_pairplot_raises_keyerror_with_single_level_multiindex():
    """Test that pairplot raises KeyError with single level MultiIndex columns"""
    data = {
        ("A",): np.random.rand(100),
        ("B",): np.random.rand(100),
    }
    df = pd.DataFrame(data)
    with pytest.raises(KeyError):
        sns.pairplot(df)

def test_pairplot_works_with_regular_dataframe():
    """Test that pairplot works normally with regular DataFrame (regression test)"""
    data = {
        "A1": np.random.rand(100),
        "A2": np.random.rand(100),
        "B1": np.random.rand(100),
        "B2": np.random.rand(100),
    }
    df = pd.DataFrame(data)
    # Should not raise any exception
    g = sns.pairplot(df)
    assert g is not None
