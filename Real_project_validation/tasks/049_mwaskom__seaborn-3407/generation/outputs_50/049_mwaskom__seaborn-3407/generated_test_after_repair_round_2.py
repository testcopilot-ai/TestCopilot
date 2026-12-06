import numpy as np
import pandas as pd
import seaborn as sns
from seaborn import axisgrid as ag
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

class TestPairGridMultiIndex:
    """Regression tests for pairplot with MultiIndex columns."""

    def setup_method(self):
        self.df = pd.DataFrame({
            "x": np.random.rand(20),
            "y": np.random.rand(20),
            "z": np.random.rand(20),
        })

    def test_pairplot_multiindex_two_levels(self):
        """Scenario 1: pairplot with MultiIndex DataFrame having two-level column tuples."""
        cols = pd.MultiIndex.from_tuples([("A", "1"), ("A", "2"), ("B", "1")])
        df_multi = self.df.set_axis(cols, axis=1)
        g = ag.pairplot(df_multi)
        assert list(g.diag_vars) == list(cols)

    def test_pairplot_multiindex_mixed_types(self):
        """Scenario 2: pairplot with MultiIndex where levels are mixed types."""
        cols = pd.MultiIndex.from_arrays([["x", "y", "z"], [1, 2, 3]])
        df_multi = self.df.set_axis(cols, axis=1)
        g = ag.pairplot(df_multi)
        assert list(g.diag_vars) == list(cols)

    def test_pairplot_multiindex_single_column(self):
        """Scenario 3: pairplot with MultiIndex DataFrame having only one column."""
        cols = pd.MultiIndex.from_tuples([("A", "1")])
        df_single = pd.DataFrame(np.random.rand(20, 1), columns=cols)
        g = ag.pairplot(df_single)
        assert list(g.diag_vars) == list(cols)

    def test_pairplot_multiindex_three_levels(self):
        """Scenario 4: pairplot with MultiIndex having three levels."""
        cols = pd.MultiIndex.from_tuples([("A", "1", "x"), ("A", "2", "y")])
        df_multi = pd.DataFrame(np.random.rand(20, 2), columns=cols)
        g = ag.pairplot(df_multi)
        assert list(g.diag_vars) == list(cols)

    def test_pairplot_multiindex_nonunique_first_level(self):
        """Scenario 5: pairplot with MultiIndex where first level has duplicates."""
        cols = pd.MultiIndex.from_tuples([("A", "1"), ("A", "2"), ("A", "3")])
        df_multi = self.df.set_axis(cols, axis=1)
        g = ag.pairplot(df_multi)
        assert list(g.diag_vars) == list(cols)

    def test_pairplot_regular_index(self):
        """Scenario 6: pairplot with regular (non-MultiIndex) columns works normally."""
        g = ag.pairplot(self.df)
        assert list(g.diag_vars) == list(self.df.columns)

    def test_pairplot_multiindex_with_vars(self):
        """Scenario 7: pairplot with MultiIndex and specifying vars parameter."""
        cols = pd.MultiIndex.from_tuples([("A", "1"), ("A", "2"), ("B", "1")])
        df_multi = self.df.set_axis(cols, axis=1)
        g = ag.pairplot(df_multi, vars=[("A", "1"), ("B", "1")])
        assert list(g.diag_vars) == [("A", "1"), ("B", "1")]

    def test_pairplot_multiindex_with_nan(self):
        """Scenario 8: pairplot with MultiIndex DataFrame containing NaN values."""
        cols = pd.MultiIndex.from_tuples([("A", "1"), ("A", "2"), ("B", "1")])
        df_multi = self.df.set_axis(cols, axis=1)
        df_multi.iloc[0, 0] = np.nan
        g = ag.pairplot(df_multi, dropna=True)
        assert list(g.diag_vars) == list(cols)