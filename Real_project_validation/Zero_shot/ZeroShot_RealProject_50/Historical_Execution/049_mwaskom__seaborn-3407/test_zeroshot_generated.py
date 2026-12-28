import numpy as np
import pandas as pd
import pytest
import seaborn as sns
from seaborn import axisgrid as ag


class TestPairGridMultiIndex:
    """Tests for PairGrid with MultiIndex columns."""

    def test_pairplot_multiindex_columns(self):
        """pairplot should not raise KeyError with MultiIndex DataFrame."""
        data = {
            ("A", "1"): np.random.rand(100),
            ("A", "2"): np.random.rand(100),
            ("B", "1"): np.random.rand(100),
            ("B", "2"): np.random.rand(100),
        }
        df = pd.DataFrame(data)
        # This should not raise KeyError
        g = sns.pairplot(df)
        # Verify that the grid was created with correct variables
        expected_vars = list(df.columns)
        assert list(g.diag_vars) == expected_vars

    def test_pairgrid_multiindex_columns(self):
        """PairGrid should handle MultiIndex columns directly."""
        cols = pd.MultiIndex.from_arrays([["x", "y"], [1, 2]])
        df = pd.DataFrame(np.random.rand(100, 2), columns=cols)
        g = ag.PairGrid(df)
        # This should not raise KeyError
        g.map_diag(sns.histplot)
        expected_vars = list(cols)
        assert list(g.diag_vars) == expected_vars

    def test_pairplot_multiindex_with_hue(self):
        """pairplot with MultiIndex columns and hue should work."""
        cols = pd.MultiIndex.from_arrays([["x", "y"], [1, 2]])
        df = pd.DataFrame(np.random.rand(100, 2), columns=cols)
        df["hue"] = np.random.choice(["a", "b"], 100)
        # This should not raise KeyError
        g = sns.pairplot(df, hue="hue")
        expected_vars = list(cols)
        assert list(g.diag_vars) == expected_vars

    def test_pairgrid_multiindex_map_diag(self):
        """PairGrid.map_diag should work with MultiIndex columns."""
        cols = pd.MultiIndex.from_arrays([["x", "y"], [1, 2]])
        df = pd.DataFrame(np.random.rand(100, 2), columns=cols)
        g = ag.PairGrid(df)
        # This should not raise KeyError
        g.map_diag(sns.kdeplot)
        expected_vars = list(cols)
        assert list(g.diag_vars) == expected_vars

    def test_pairplot_multiindex_corner(self):
        """pairplot with corner=True and MultiIndex columns."""
        cols = pd.MultiIndex.from_arrays([["x", "y", "z"], [1, 2, 3]])
        df = pd.DataFrame(np.random.rand(100, 3), columns=cols)
        # This should not raise KeyError
        g = sns.pairplot(df, corner=True)
        expected_vars = list(cols)
        assert list(g.diag_vars) == expected_vars

    def test_pairplot_multiindex_vars_subset(self):
        """pairplot with vars parameter and MultiIndex columns."""
        cols = pd.MultiIndex.from_arrays([["x", "y", "z"], [1, 2, 3]])
        df = pd.DataFrame(np.random.rand(100, 3), columns=cols)
        selected_vars = [("x", 1), ("y", 2)]
        # This should not raise KeyError
        g = sns.pairplot(df, vars=selected_vars)
        assert list(g.diag_vars) == selected_vars

    def test_pairplot_multiindex_diag_kind_hist(self):
        """pairplot with diag_kind='hist' and MultiIndex columns."""
        cols = pd.MultiIndex.from_arrays([["x", "y"], [1, 2]])
        df = pd.DataFrame(np.random.rand(100, 2), columns=cols)
        # This should not raise KeyError
        g = sns.pairplot(df, diag_kind="hist")
        expected_vars = list(cols)
        assert list(g.diag_vars) == expected_vars

    def test_pairplot_multiindex_diag_kind_kde(self):
        """pairplot with diag_kind='kde' and MultiIndex columns."""
        cols = pd.MultiIndex.from_arrays([["x", "y"], [1, 2]])
        df = pd.DataFrame(np.random.rand(100, 2), columns=cols)
        # This should not raise KeyError
        g = sns.pairplot(df, diag_kind="kde")
        expected_vars = list(cols)
        assert list(g.diag_vars) == expected_vars

    def test_pairplot_multiindex_dropna(self):
        """pairplot with dropna=True and MultiIndex columns."""
        cols = pd.MultiIndex.from_arrays([["x", "y"], [1, 2]])
        df = pd.DataFrame(np.random.rand(100, 2), columns=cols)
        df.iloc[0, 0] = np.nan
        # This should not raise KeyError
        g = sns.pairplot(df, dropna=True)
        expected_vars = list(cols)
        assert list(g.diag_vars) == expected_vars

    def test_pairplot_multiindex_markers(self):
        """pairplot with markers and MultiIndex columns."""
        cols = pd.MultiIndex.from_arrays([["x", "y"], [1, 2]])
        df = pd.DataFrame(np.random.rand(100, 2), columns=cols)
        df["hue"] = np.random.choice(["a", "b"], 100)
        # This should not raise KeyError
        g = sns.pairplot(df, hue="hue", markers=["o", "s"])
        expected_vars = list(cols)
        assert list(g.diag_vars) == expected_vars