import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from seaborn import scatterplot
from seaborn._oldcore import categorical_order


class TestScatterPlotter:

    def test_hue_order(self, long_df):
        order = categorical_order(long_df["a"])
        unused = order.pop()
        ax = scatterplot(data=long_df, x="x", y="y", hue="a", hue_order=order)
        points = ax.collections[0]
        assert (points.get_facecolors()[long_df["a"] == unused] == 0).all()
        assert [t.get_text() for t in ax.legend_.texts] == order