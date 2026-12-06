import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from seaborn import scatterplot
from seaborn._oldcore import categorical_order


class TestScatterPlotterHueOrder:

    def test_hue_order_with_unused_category(self):
        """Test that scatterplot handles hue_order with unused categories."""
        rs = np.random.RandomState(42)
        n = 50
        df = pd.DataFrame({
            "x": rs.randn(n),
            "y": rs.randn(n),
            "a": np.random.choice(["a", "b", "c"], n)
        })

        order = categorical_order(df["a"])
        unused = order.pop()

        ax = scatterplot(data=df, x="x", y="y", hue="a", hue_order=order)
        points = ax.collections[0]
        assert (points.get_facecolors()[df["a"] == unused] == 0).all()
        assert [t.get_text() for t in ax.legend_.texts] == order
        plt.close("all")

    def test_hue_order_with_string_unused(self):
        """Test scatterplot with string hue values and unused category."""
        rs = np.random.RandomState(42)
        n = 50
        df = pd.DataFrame({
            "x": rs.randn(n),
            "y": rs.randn(n),
            "hue": np.random.choice(["cat", "dog", "bird"], n)
        })

        order = ["cat", "dog"]

        ax = scatterplot(data=df, x="x", y="y", hue="hue", hue_order=order)
        points = ax.collections[0]
        assert (points.get_facecolors()[df["hue"] == "bird"] == 0).all()
        assert [t.get_text() for t in ax.legend_.texts] == order
        plt.close("all")

    def test_hue_order_with_numeric_unused(self):
        """Test scatterplot with numeric hue values and unused category."""
        rs = np.random.RandomState(42)
        n = 50
        df = pd.DataFrame({
            "x": rs.randn(n),
            "y": rs.randn(n),
            "hue": np.random.choice([1, 2, 3], n)
        })

        order = [1, 2]

        ax = scatterplot(data=df, x="x", y="y", hue="hue", hue_order=order)
        points = ax.collections[0]
        assert (points.get_facecolors()[df["hue"] == 3] == 0).all()
        assert [t.get_text() for t in ax.legend_.texts] == [str(o) for o in order]
        plt.close("all")

    def test_hue_order_with_boolean_unused(self):
        """Test scatterplot with boolean hue values and unused category."""
        rs = np.random.RandomState(42)
        n = 50
        df = pd.DataFrame({
            "x": rs.randn(n),
            "y": rs.randn(n),
            "hue": np.random.choice([True, False], n)
        })

        order = [True]

        ax = scatterplot(data=df, x="x", y="y", hue="hue", hue_order=order)
        points = ax.collections[0]
        assert (points.get_facecolors()[df["hue"] == False] == 0).all()
        assert [t.get_text() for t in ax.legend_.texts] == [str(o) for o in order]
        plt.close("all")

    def test_hue_order_multiple_same_value(self):
        """Test scatterplot with multiple points having the unused hue value."""
        rs = np.random.RandomState(42)
        n = 50
        df = pd.DataFrame({
            "x": rs.randn(n),
            "y": rs.randn(n),
            "a": np.random.choice(["a", "b", "c"], n)
        })

        order = ["a", "b"]

        ax = scatterplot(data=df, x="x", y="y", hue="a", hue_order=order)
        points = ax.collections[0]
        assert (points.get_facecolors()[df["a"] == "c"] == 0).all()
        assert [t.get_text() for t in ax.legend_.texts] == order
        plt.close("all")