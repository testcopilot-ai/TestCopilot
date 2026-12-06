import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from seaborn import scatterplot, PairGrid, load_dataset
from seaborn._oldcore import categorical_order
from seaborn.palettes import color_palette

class TestScatterPlotter:
    """Regression tests for scatterplot hue mapping issue."""

    def test_hue_order(self):
        """Test scatterplot with hue_order that excludes some categories."""
        long_df = pd.DataFrame({
            "x": [1, 2, 3, 4, 5],
            "y": [2, 4, 1, 3, 5],
            "a": ["a", "b", "c", "a", "b"]
        })
        order = categorical_order(long_df["a"])
        unused = order.pop()
        ax = scatterplot(data=long_df, x="x", y="y", hue="a", hue_order=order)
        points = ax.collections[0]
        assert (points.get_facecolors()[long_df["a"] == unused] == 0).all()
        assert [t.get_text() for t in ax.legend_.texts] == order
        plt.close("all")