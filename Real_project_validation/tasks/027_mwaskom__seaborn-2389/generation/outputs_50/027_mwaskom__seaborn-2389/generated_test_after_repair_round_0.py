import numpy as np
import pandas as pd
import matplotlib as mpl
from matplotlib import colors as mpl_colors
import numpy.testing as npt
import seaborn as sns
from seaborn import matrix as mat

class TestClustermapCategoricalColors:
    """Regression tests for categorical colors in clustermap."""

    def setup_method(self):
        """Set up test data."""
        np.random.seed(42)
        self.df_norm = pd.DataFrame(np.random.randn(10, 10))
        self.row_colors = pd.Series(
            ['red', 'blue', 'green', 'red', 'blue', 'green', 'red', 'blue', 'green', 'red'],
            dtype="category"
        )
        self.col_colors = pd.Series(
            ['red', 'blue', 'green', 'red', 'blue', 'green', 'red', 'blue', 'green', 'red'],
            dtype="category",
            index=self.df_norm.columns
        )

    def test_categorical_row_colors_no_white(self):
        """Test that categorical row_colors without 'white' category works."""
        kws = {
            'data': self.df_norm,
            'row_colors': self.row_colors,
            'col_colors': self.col_colors,
        }
        cg = mat.ClusterGrid(**kws)
        exp_row_colors = list(map(mpl.colors.to_rgb, self.row_colors))
        exp_col_colors = list(map(mpl.colors.to_rgb, self.col_colors))
        npt.assert_array_equal(cg.row_colors, exp_row_colors)
        npt.assert_array_equal(cg.col_colors, exp_col_colors)
        assert len(cg.fig.axes) == 6

    def test_categorical_col_colors_no_white(self):
        """Test that categorical col_colors without 'white' category works."""
        kws = {
            'data': self.df_norm,
            'col_colors': self.col_colors,
        }
        cg = mat.ClusterGrid(**kws)
        exp_col_colors = list(map(mpl.colors.to_rgb, self.col_colors))
        npt.assert_array_equal(cg.col_colors, exp_col_colors)
        assert len(cg.fig.axes) == 6

    def test_categorical_row_colors_with_nan(self):
        """Test that categorical row_colors with NaN values works."""
        row_colors_nan = self.row_colors.copy()
        row_colors_nan.iloc[0] = np.nan
        kws = {
            'data': self.df_norm,
            'row_colors': row_colors_nan,
        }
        cg = mat.ClusterGrid(**kws)
        exp_row_colors = list(map(mpl.colors.to_rgb, row_colors_nan.fillna('white')))
        npt.assert_array_equal(cg.row_colors, exp_row_colors)
        assert len(cg.fig.axes) == 6

    def test_categorical_col_colors_with_nan(self):
        """Test that categorical col_colors with NaN values works."""
        col_colors_nan = self.col_colors.copy()
        col_colors_nan.iloc[0] = np.nan
        kws = {
            'data': self.df_norm,
            'col_colors': col_colors_nan,
        }
        cg = mat.ClusterGrid(**kws)
        exp_col_colors = list(map(mpl.colors.to_rgb, col_colors_nan.fillna('white')))
        npt.assert_array_equal(cg.col_colors, exp_col_colors)
        assert len(cg.fig.axes) == 6

    def test_categorical_colors_with_white_category(self):
        """Test that categorical colors with 'white' category works."""
        row_colors_white = pd.Series(
            ['white', 'blue', 'green', 'white', 'blue', 'green', 'white', 'blue', 'green', 'white'],
            dtype="category"
        )
        kws = {
            'data': self.df_norm,
            'row_colors': row_colors_white,
        }
        cg = mat.ClusterGrid(**kws)
        exp_row_colors = list(map(mpl.colors.to_rgb, row_colors_white))
        npt.assert_array_equal(cg.row_colors, exp_row_colors)
        assert len(cg.fig.axes) == 6

    def test_non_categorical_colors_with_nan(self):
        """Test that non-categorical colors with NaN values works."""
        row_colors_obj = pd.Series(
            ['red', 'blue', 'green', 'red', 'blue', 'green', 'red', 'blue', 'green', 'red'],
            dtype="object"
        )
        row_colors_obj.iloc[0] = np.nan
        kws = {
            'data': self.df_norm,
            'row_colors': row_colors_obj,
        }
        cg = mat.ClusterGrid(**kws)
        exp_row_colors = list(map(mpl.colors.to_rgb, row_colors_obj.fillna('white')))
        npt.assert_array_equal(cg.row_colors, exp_row_colors)
        assert len(cg.fig.axes) == 6

    def test_mixed_dtype_colors(self):
        """Test that mixed dtype colors (categorical and object) works."""
        row_colors_mixed = pd.DataFrame({
            'cat': pd.Series(['red', 'blue', 'green', 'red', 'blue', 'green', 'red', 'blue', 'green', 'red'], dtype="category"),
            'obj': pd.Series(['red', 'blue', 'green', 'red', 'blue', 'green', 'red', 'blue', 'green', 'red'], dtype="object"),
        })
        row_colors_mixed.iloc[0, 0] = np.nan
        row_colors_mixed.iloc[1, 1] = np.nan
        kws = {
            'data': self.df_norm,
            'row_colors': row_colors_mixed,
        }
        cg = mat.ClusterGrid(**kws)
        exp_row_colors = list(map(mpl.colors.to_rgb, row_colors_mixed.fillna('white')))
        npt.assert_array_equal(cg.row_colors, exp_row_colors)
        assert len(cg.fig.axes) == 6

    def test_categorical_colors_no_nan(self):
        """Test that categorical colors without NaN values works."""
        kws = {
            'data': self.df_norm,
            'row_colors': self.row_colors,
        }
        cg = mat.ClusterGrid(**kws)
        exp_row_colors = list(map(mpl.colors.to_rgb, self.row_colors))
        npt.assert_array_equal(cg.row_colors, exp_row_colors)
        assert len(cg.fig.axes) == 6