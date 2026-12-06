import numpy as np
import pandas as pd
import matplotlib as mpl
import numpy.testing as npt
from seaborn import matrix as mat


class TestClustermap:

    def setup_method(self):
        np.random.seed(42)
        self.df_norm = pd.DataFrame(
            np.random.randn(10, 10),
            columns=[f"col_{i}" for i in range(10)],
            index=[f"row_{i}" for i in range(10)],
        )
        self.default_kws = dict(
            row_cluster=True,
            col_cluster=True,
            row_linkage=None,
            col_linkage=None,
        )
        self.row_colors = ["red", "blue", "green"] * 3 + ["red"]
        self.col_colors = ["red", "blue", "green"] * 3 + ["red"]

    def test_categorical_colors_input(self):
        kws = self.default_kws.copy()

        row_colors = pd.Series(self.row_colors, dtype="category")
        col_colors = pd.Series(
            self.col_colors, dtype="category", index=self.df_norm.columns
        )

        kws['row_colors'] = row_colors
        kws['col_colors'] = col_colors

        exp_row_colors = list(map(mpl.colors.to_rgb, row_colors))
        exp_col_colors = list(map(mpl.colors.to_rgb, col_colors))

        cg = mat.ClusterGrid(self.df_norm, **kws)
        npt.assert_array_equal(cg.row_colors, exp_row_colors)
        npt.assert_array_equal(cg.col_colors, exp_col_colors)

        assert len(cg.fig.axes) == 6