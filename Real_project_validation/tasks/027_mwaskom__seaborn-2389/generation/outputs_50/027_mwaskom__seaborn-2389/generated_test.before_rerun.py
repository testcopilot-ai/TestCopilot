import numpy as np
import pandas as pd
import matplotlib as mpl
from matplotlib import colors as mpl_colors
import numpy.testing as npt
import seaborn as sns
from seaborn import matrix as mat

class TestClustermap:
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

    def test_categorical_colors_input(self):
        """Test that categorical row_colors and col_colors without 'white' category works."""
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