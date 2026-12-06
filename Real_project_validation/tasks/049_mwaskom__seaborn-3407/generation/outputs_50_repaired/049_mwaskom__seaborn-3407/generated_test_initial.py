import numpy as np
import pandas as pd
import seaborn as sns
from seaborn import axisgrid as ag
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for testing


class TestPairGridMultiIndex:
    """Regression tests for pairplot with MultiIndex columns."""

    def test_pairplot_multiindex_strings(self):
        """pairplot should handle MultiIndex columns with string levels."""
        data = {
            ("A", "1"): np.random.rand(50),
            ("A", "2"): np.random.rand(50),
            ("B", "1"): np.random.rand(50),
            ("B", "2"): np.random.rand(50),
        }
        df = pd.DataFrame(data)
        g = ag.pairplot(df)
        assert g.diag_vars is not None
        assert len(g.diag_vars) == 4

    def test_pairplot_multiindex_integers(self):
        """pairplot should handle MultiIndex columns with integer levels."""
        data = {
            (0, 1): np.random.rand(50),
            (0, 2): np.random.rand(50),
            (1, 1): np.random.rand(50),
            (1, 2): np.random.rand(50),
        }
        df = pd.DataFrame(data)
        g = ag.pairplot(df)
        assert g.diag_vars is not None
        assert len(g.diag_vars) == 4

    def test_pairplot_multiindex_mixed_types(self):
        """pairplot should handle MultiIndex columns with mixed types."""
        data = {
            ("x", 1): np.random.rand(50),
            ("y", 2): np.random.rand(50),
        }
        df = pd.DataFrame(data)
        g = ag.pairplot(df)
        assert g.diag_vars is not None
        assert len(g.diag_vars) == 2

    def test_pairplot_multiindex_with_vars(self):
        """pairplot should handle MultiIndex columns with vars parameter."""
        data = {
            ("A", "1"): np.random.rand(50),
            ("A", "2"): np.random.rand(50),
            ("B", "1"): np.random.rand(50),
        }
        df = pd.DataFrame(data)
        g = ag.pairplot(df, vars=[("A", "1"), ("B", "1")])
        assert g.diag_vars is not None
        assert len(g.diag_vars) == 2

    def test_pairplot_multiindex_with_x_y_vars(self):
        """pairplot should handle MultiIndex columns with x_vars and y_vars."""
        data = {
            ("A", "1"): np.random.rand(50),
            ("A", "2"): np.random.rand(50),
            ("B", "1"): np.random.rand(50),
            ("B", "2"): np.random.rand(50),
        }
        df = pd.DataFrame(data)
        g = ag.pairplot(df, x_vars=[("A", "1")], y_vars=[("B", "1")])
        assert g.diag_vars is not None

    def test_pairplot_multiindex_with_hue(self):
        """pairplot should handle MultiIndex columns with hue variable."""
        data = {
            ("A", "1"): np.random.rand(50),
            ("A", "2"): np.random.rand(50),
            ("B", "1"): np.random.rand(50),
            ("B", "2"): np.random.rand(50),
        }
        df = pd.DataFrame(data)
        df["hue"] = np.random.choice(["a", "b"], 50)
        g = ag.pairplot(df, hue="hue")
        assert g.diag_vars is not None
        assert len(g.diag_vars) == 4

    def test_pairplot_multiindex_diag_kde(self):
        """pairplot should handle MultiIndex columns with diag_kind='kde'."""
        data = {
            ("A", "1"): np.random.rand(50),
            ("A", "2"): np.random.rand(50),
            ("B", "1"): np.random.rand(50),
            ("B", "2"): np.random.rand(50),
        }
        df = pd.DataFrame(data)
        g = ag.pairplot(df, diag_kind="kde")
        assert g.diag_vars is not None
        assert len(g.diag_vars) == 4

    def test_pairplot_multiindex_corner(self):
        """pairplot should handle MultiIndex columns with corner=True."""
        data = {
            ("A", "1"): np.random.rand(50),
            ("A", "2"): np.random.rand(50),
            ("B", "1"): np.random.rand(50),
            ("B", "2"): np.random.rand(50),
        }
        df = pd.DataFrame(data)
        g = ag.pairplot(df, corner=True)
        assert g.diag_vars is not None
        assert len(g.diag_vars) == 4