import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from seaborn import scatterplot, PairGrid
from seaborn._oldcore import categorical_order
from seaborn.palettes import color_palette

class TestHueOrderRegression:
    """Regression tests for hue_order with scatterplot and PairGrid."""

    def test_scatterplot_hue_order_omits_level(self):
        """scatterplot with categorical hue and hue_order omitting a level should not error."""
        rs = np.random.RandomState(42)
        n = 30
        df = pd.DataFrame({
            "x": rs.randn(n),
            "y": rs.randn(n),
            "hue": np.random.choice(["a", "b", "c"], n),
        })
        order = ["a", "b"]  # omit "c"
        ax = scatterplot(data=df, x="x", y="y", hue="hue", hue_order=order)
        # Check that points for omitted level are transparent
        points = ax.collections[0]
        facecolors = points.get_facecolors()
        mask_omitted = df["hue"] == "c"
        # In the fixed version, omitted hue points get (0,0,0,0)
        assert (facecolors[mask_omitted] == 0).all(), (
            "Points with omitted hue level should be transparent"
        )
        # Legend should only contain the specified order
        if ax.legend_ is not None:
            legend_texts = [t.get_text() for t in ax.legend_.texts]
            assert legend_texts == order, (
                f"Legend should contain {order}, got {legend_texts}"
            )
        plt.close("all")

    def test_pairgrid_map_with_hue_kwarg(self):
        """PairGrid.map with scatterplot and hue as keyword argument should not error."""
        iris = sns.load_dataset("iris")
        g = PairGrid(iris, y_vars=["sepal_length", "sepal_width"],
                     x_vars=["petal_length", "petal_width"])
        # This is the exact usage from the issue that caused the error
        g.map(sns.scatterplot, hue=iris["species"])
        # If we reach here without exception, the test passes
        plt.close("all")

    def test_scatterplot_hue_order_all_levels(self):
        """scatterplot with hue_order containing all levels should work normally."""
        rs = np.random.RandomState(42)
        n = 30
        df = pd.DataFrame({
            "x": rs.randn(n),
            "y": rs.randn(n),
            "hue": np.random.choice(["a", "b", "c"], n),
        })
        order = ["a", "b", "c"]
        ax = scatterplot(data=df, x="x", y="y", hue="hue", hue_order=order)
        # Should not raise
        plt.close("all")

    def test_scatterplot_hue_order_with_nan(self):
        """scatterplot with categorical hue, hue_order, and NaN values should not error."""
        rs = np.random.RandomState(42)
        n = 30
        df = pd.DataFrame({
            "x": rs.randn(n),
            "y": rs.randn(n),
            "hue": np.random.choice(["a", "b", "c"], n).astype(object),
        })
        df.loc[0, "hue"] = np.nan
        order = ["a", "b"]
        ax = scatterplot(data=df, x="x", y="y", hue="hue", hue_order=order)
        # Should not raise
        plt.close("all")

    def test_scatterplot_hue_order_numeric_hue(self):
        """scatterplot with numeric hue and hue_order should be handled gracefully."""
        rs = np.random.RandomState(42)
        n = 30
        df = pd.DataFrame({
            "x": rs.randn(n),
            "y": rs.randn(n),
            "hue": rs.rand(n) * 10,
        })
        # hue_order is not typically used with numeric hue, but should not crash
        order = [1.0, 5.0, 9.0]
        ax = scatterplot(data=df, x="x", y="y", hue="hue", hue_order=order)
        # Should not raise
        plt.close("all")

    def test_pairgrid_hue_in_constructor(self):
        """PairGrid with hue in constructor should work (regression check)."""
        iris = sns.load_dataset("iris")
        g = PairGrid(iris, y_vars=["sepal_length", "sepal_width"],
                     x_vars=["petal_length", "petal_width"],
                     hue="species")
        g.map(sns.scatterplot)
        # Should not raise
        plt.close("all")