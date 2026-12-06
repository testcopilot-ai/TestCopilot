import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from seaborn import scatterplot, PairGrid, load_dataset
from seaborn._oldcore import categorical_order
from seaborn.palettes import color_palette

class TestPairGridHueMapping:
    """Regression tests for PairGrid hue mapping issue."""

    def test_categorical_hue_not_in_data(self):
        """Test PairGrid.map with categorical hue values not in original data."""
        iris = load_dataset("iris")
        # Create a subset of data to ensure some species are missing
        subset = iris[iris["species"].isin(["setosa", "versicolor"])]
        g = PairGrid(subset, y_vars=["sepal_length", "sepal_width"], 
                     x_vars=["petal_length", "petal_width"])
        # Pass hue with all three species, including one not in subset
        g.map(scatterplot, hue=iris["species"])
        plt.close("all")

    def test_numerical_hue(self):
        """Test PairGrid.map with numerical hue variable."""
        iris = load_dataset("iris")
        g = PairGrid(iris, y_vars=["sepal_length", "sepal_width"], 
                     x_vars=["petal_length", "petal_width"])
        g.map(scatterplot, hue=iris["petal_length"])
        plt.close("all")

    def test_categorical_hue_subset(self):
        """Test PairGrid.map with categorical hue that is a subset of data."""
        iris = load_dataset("iris")
        # Use only two species in the hue variable
        hue_subset = iris["species"][iris["species"].isin(["setosa", "versicolor"])]
        g = PairGrid(iris, y_vars=["sepal_length", "sepal_width"], 
                     x_vars=["petal_length", "petal_width"])
        g.map(scatterplot, hue=hue_subset)
        plt.close("all")

    def test_categorical_hue_with_extra_category(self):
        """Test PairGrid.map with categorical hue containing extra category not in data."""
        iris = load_dataset("iris")
        # Create hue with an additional category not present
        hue_with_extra = iris["species"].copy()
        hue_with_extra.iloc[0] = "unknown_species"
        g = PairGrid(iris, y_vars=["sepal_length", "sepal_width"], 
                     x_vars=["petal_length", "petal_width"])
        g.map(scatterplot, hue=hue_with_extra)
        plt.close("all")

    def test_categorical_hue_with_hue_order(self):
        """Test PairGrid.map with categorical hue and hue_order parameter."""
        iris = load_dataset("iris")
        order = categorical_order(iris["species"])
        unused = order.pop()  # Remove one category from order
        g = PairGrid(iris, y_vars=["sepal_length", "sepal_width"], 
                     x_vars=["petal_length", "petal_width"])
        g.map(scatterplot, hue=iris["species"], hue_order=order)
        plt.close("all")

    def test_categorical_hue_with_palette(self):
        """Test PairGrid.map with categorical hue and palette parameter."""
        iris = load_dataset("iris")
        g = PairGrid(iris, y_vars=["sepal_length", "sepal_width"], 
                     x_vars=["petal_length", "petal_width"])
        g.map(scatterplot, hue=iris["species"], palette="Set2")
        plt.close("all")

    def test_categorical_hue_with_hue_norm(self):
        """Test PairGrid.map with categorical hue and hue_norm parameter."""
        iris = load_dataset("iris")
        g = PairGrid(iris, y_vars=["sepal_length", "sepal_width"], 
                     x_vars=["petal_length", "petal_width"])
        g.map(scatterplot, hue=iris["species"], hue_norm=(0, 1))
        plt.close("all")

    def test_categorical_hue_no_legend(self):
        """Test PairGrid.map with categorical hue and legend=False."""
        iris = load_dataset("iris")
        g = PairGrid(iris, y_vars=["sepal_length", "sepal_width"], 
                     x_vars=["petal_length", "petal_width"])
        g.map(scatterplot, hue=iris["species"], legend=False)
        plt.close("all")

    def test_scatterplot_hue_order(self):
        """Test scatterplot directly with hue_order that excludes some categories."""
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