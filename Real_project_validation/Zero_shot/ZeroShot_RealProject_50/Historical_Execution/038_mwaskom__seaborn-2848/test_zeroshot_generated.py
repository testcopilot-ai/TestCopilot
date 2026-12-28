import pytest
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from seaborn import scatterplot, PairGrid, load_dataset
from seaborn._oldcore import categorical_order

# Clean up matplotlib figures after tests
@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close('all')


class TestPairGridHueMap:
    """Tests for PairGrid hue mapping bug (issue #2848)"""
    
    def test_scatterplot_with_hue_order_unused_levels(self):
        """Test that scatterplot handles hue_order with unused levels"""
        df = pd.DataFrame({
            'x': [1, 2, 3, 4],
            'y': [5, 6, 7, 8],
            'hue': ['a', 'b', 'c', 'a']
        })
        
        order = categorical_order(df['hue'])
        unused = order.pop()  # Remove one level so it's unused
        
        ax = scatterplot(data=df, x='x', y='y', hue='hue', hue_order=order)
        points = ax.collections[0]
        
        # Points with unused hue level should be transparent
        assert (points.get_facecolors()[df['hue'] == unused] == 0).all()
        # Legend should only show used levels
        assert [t.get_text() for t in ax.legend_.texts] == order
    
    def test_pairgrid_map_with_hue(self):
        """Test that PairGrid.map works with hue parameter"""
        iris = load_dataset("iris")
        g = PairGrid(iris, y_vars=["sepal_length", "sepal_width"], 
                     x_vars=["petal_length", "petal_width"])
        
        # This should not raise KeyError or TypeError
        g.map(scatterplot, hue=iris["species"])
        
        # Verify plots were created
        assert g.axes is not None
        assert g.axes.shape == (2, 2)
    
    def test_pairgrid_map_with_hue_and_regplot(self):
        """Test that PairGrid.map works with hue and subsequent regplot"""
        iris = load_dataset("iris")
        g = PairGrid(iris, y_vars=["sepal_length", "sepal_width"], 
                     x_vars=["petal_length", "petal_width"])
        
        # This should not raise KeyError or TypeError
        g.map(scatterplot, hue=iris["species"])
        g.map(sns.regplot, scatter=False)
        
        # Verify plots were created
        assert g.axes is not None
    
    def test_pairgrid_map_with_categorical_hue(self):
        """Test that PairGrid.map works with categorical hue column"""
        df = pd.DataFrame({
            'x': [1, 2, 3, 4, 5, 6],
            'y': [2, 4, 6, 8, 10, 12],
            'z': [3, 6, 9, 12, 15, 18],
            'cat': ['a', 'b', 'c', 'a', 'b', 'c']
        })
        
        g = PairGrid(df, y_vars=["y", "z"], x_vars=["x"])
        
        # This should not raise KeyError or TypeError
        g.map(scatterplot, hue=df["cat"])
        
        # Verify plots were created
        assert g.axes is not None
        assert g.axes.shape == (2, 1)
    
    def test_pairgrid_map_with_hue_order(self):
        """Test that PairGrid.map works with hue_order parameter"""
        iris = load_dataset("iris")
        g = PairGrid(iris, y_vars=["sepal_length", "sepal_width"], 
                     x_vars=["petal_length", "petal_width"])
        
        # Use a subset of species as hue_order
        hue_order = ["setosa", "versicolor"]
        
        # This should not raise KeyError or TypeError
        g.map(scatterplot, hue=iris["species"], hue_order=hue_order)
        
        # Verify plots were created
        assert g.axes is not None
    
    def test_pairgrid_map_with_numeric_hue(self):
        """Test that PairGrid.map works with numeric hue (should still work)"""
        iris = load_dataset("iris")
        g = PairGrid(iris, y_vars=["sepal_length", "sepal_width"], 
                     x_vars=["petal_length", "petal_width"])
        
        # Numeric hue should work fine
        g.map(scatterplot, hue=iris["sepal_length"])
        
        assert g.axes is not None
    
    def test_pairgrid_map_with_hue_and_missing_levels(self):
        """Test that PairGrid.map handles hue with levels not in data"""
        iris = load_dataset("iris")
        g = PairGrid(iris, y_vars=["sepal_length", "sepal_width"], 
                     x_vars=["petal_length", "petal_width"])
        
        # Use hue_order with a level not present in data
        hue_order = ["setosa", "versicolor", "virginica", "nonexistent"]
        
        # This should not raise KeyError or TypeError
        g.map(scatterplot, hue=iris["species"], hue_order=hue_order)
        
        assert g.axes is not None
    
    def test_pairgrid_map_with_hue_and_palette(self):
        """Test that PairGrid.map works with hue and custom palette"""
        iris = load_dataset("iris")
        g = PairGrid(iris, y_vars=["sepal_length", "sepal_width"], 
                     x_vars=["petal_length", "petal_width"])
        
        # This should not raise KeyError or TypeError
        g.map(scatterplot, hue=iris["species"], palette="Set2")
        
        assert g.axes is not None
    
    def test_pairgrid_map_with_hue_and_legend(self):
        """Test that PairGrid.map with hue produces correct legend"""
        iris = load_dataset("iris")
        g = PairGrid(iris, y_vars=["sepal_length", "sepal_width"], 
                     x_vars=["petal_length", "petal_width"])
        
        g.map(scatterplot, hue=iris["species"])
        
        # Check that legend exists and has correct entries
        for ax_row in g.axes:
            for ax in ax_row:
                if ax is not None:
                    legend = ax.get_legend()
                    if legend is not None:
                        texts = [t.get_text() for t in legend.texts]
                        assert set(texts) == {"setosa", "versicolor", "virginica"}
                        break