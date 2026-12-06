import numpy as np
import pandas as pd
import matplotlib as mpl
import numpy.testing as npt
from seaborn import matrix as mat
from seaborn import clustermap
import pytest


class TestCategoricalColorsRegression:
    """Regression tests for categorical color inputs to clustermap."""

    def setup_method(self):
        """Set up test data."""
        np.random.seed(42)
        self.df_norm = pd.DataFrame(
            np.random.randn(10, 10),
            columns=[f"col_{i}" for i in range(10)],
            index=[f"row_{i}" for i in range(10)],
        )

    def test_categorical_row_colors_without_white(self):
        """Test that categorical row_colors without 'white' category works."""
        row_colors = pd.Series(
            ["red", "blue", "green"] * 3 + ["red"],
            dtype="category",
            index=self.df_norm.index,
        )
        cg = clustermap(self.df_norm, row_colors=row_colors)
        assert len(cg.fig.axes) > 0

    def test_categorical_col_colors_without_white(self):
        """Test that categorical col_colors without 'white' category works."""
        col_colors = pd.Series(
            ["red", "blue", "green"] * 3 + ["red"],
            dtype="category",
            index=self.df_norm.columns,
        )
        cg = clustermap(self.df_norm, col_colors=col_colors)
        assert len(cg.fig.axes) > 0

    def test_categorical_row_colors_with_white(self):
        """Test that categorical row_colors with 'white' category works."""
        row_colors = pd.Series(
            ["red", "white", "blue"] * 3 + ["red"],
            dtype="category",
            index=self.df_norm.index,
        )
        cg = clustermap(self.df_norm, row_colors=row_colors)
        assert len(cg.fig.axes) > 0

    def test_categorical_row_colors_with_nan(self):
        """Test that categorical row_colors with NaN works."""
        row_colors = pd.Series(
            ["red", np.nan, "blue"] * 3 + ["red"],
            dtype="category",
            index=self.df_norm.index,
        )
        cg = clustermap(self.df_norm, row_colors=row_colors)
        assert len(cg.fig.axes) > 0

    def test_categorical_col_colors_with_nan(self):
        """Test that categorical col_colors with NaN works."""
        col_colors = pd.Series(
            ["red", np.nan, "blue"] * 3 + ["red"],
            dtype="category",
            index=self.df_norm.columns,
        )
        cg = clustermap(self.df_norm, col_colors=col_colors)
        assert len(cg.fig.axes) > 0

    def test_categorical_row_colors_dataframe(self):
        """Test that categorical DataFrame row_colors works."""
        row_colors = pd.DataFrame(
            {
                "A": pd.Categorical(["red", "blue", "green"] * 3 + ["red"]),
                "B": pd.Categorical(["blue", "green", "red"] * 3 + ["blue"]),
            },
            index=self.df_norm.index,
        )
        cg = clustermap(self.df_norm, row_colors=row_colors)
        assert len(cg.fig.axes) > 0

    def test_categorical_row_colors_dataframe_with_nan(self):
        """Test that categorical DataFrame row_colors with NaN works."""
        row_colors = pd.DataFrame(
            {
                "A": pd.Categorical(["red", np.nan, "green"] * 3 + ["red"]),
                "B": pd.Categorical(["blue", "green", np.nan] * 3 + ["blue"]),
            },
            index=self.df_norm.index,
        )
        cg = clustermap(self.df_norm, row_colors=row_colors)
        assert len(cg.fig.axes) > 0

    def test_categorical_colors_output(self):
        """Test that categorical colors produce correct RGB output."""
        row_colors = pd.Series(
            ["red", "blue", "green"] * 3 + ["red"],
            dtype="category",
            index=self.df_norm.index,
        )
        exp_row_colors = list(map(mpl.colors.to_rgb, row_colors))
        cg = clustermap(self.df_norm, row_colors=row_colors)
        npt.assert_array_equal(cg.row_colors, exp_row_colors)