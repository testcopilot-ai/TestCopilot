import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from seaborn import scatterplot, PairGrid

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
        order = ["a", "b"]
        ax = scatterplot(data=df, x="x", y="y", hue="hue", hue_order=order)
        points = ax.collections[0]
        facecolors = points.get_facecolors()
        mask_omitted = df["hue"] == "c"
        assert (facecolors[mask_omitted] == 0).all(), (
            "Points with omitted hue level should be transparent"
        )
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
        g.map(sns.scatterplot, hue=iris["species"])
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
        plt.close("all")