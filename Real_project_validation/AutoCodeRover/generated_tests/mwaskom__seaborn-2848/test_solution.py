import pytest
import seaborn as sns
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for testing

@pytest.fixture
def iris_data():
    """Load iris dataset for testing."""
    return sns.load_dataset("iris")

@pytest.fixture
def simple_data():
    """Create a simple DataFrame for testing."""
    return pd.DataFrame({
        'x': [1, 2, 3, 4, 5],
        'y': [2, 4, 6, 8, 10],
        'hue': ['a', 'b', 'a', 'b', 'a']
    })

def test_map_with_hue_series_categorical(iris_data):
    """Test that PairGrid.map works with hue as a pandas Series of categorical values."""
    g = sns.PairGrid(iris_data, y_vars=["sepal_length", "sepal_width"], 
                     x_vars=["petal_length", "petal_width"])
    g.map(sns.scatterplot, hue=iris_data["species"])
    g.map(sns.regplot, scatter=False)
    # If no exception, test passes
    assert True

def test_map_with_hue_series_numeric(iris_data):
    """Test that PairGrid.map works with hue as a pandas Series of numeric values."""
    g = sns.PairGrid(iris_data, y_vars=["sepal_length", "sepal_width"], 
                     x_vars=["petal_length", "petal_width"])
    g.map(sns.scatterplot, hue=iris_data["sepal_length"])
    g.map(sns.regplot, scatter=False)
    assert True

def test_map_with_hue_list_categorical(iris_data):
    """Test that PairGrid.map works with hue as a list of categorical values."""
    g = sns.PairGrid(iris_data, y_vars=["sepal_length", "sepal_width"], 
                     x_vars=["petal_length", "petal_width"])
    g.map(sns.scatterplot, hue=list(iris_data["species"]))
    g.map(sns.regplot, scatter=False)
    assert True

def test_map_with_hue_array_categorical(iris_data):
    """Test that PairGrid.map works with hue as a numpy array of categorical values."""
    g = sns.PairGrid(iris_data, y_vars=["sepal_length", "sepal_width"], 
                     x_vars=["petal_length", "petal_width"])
    g.map(sns.scatterplot, hue=np.array(iris_data["species"]))
    g.map(sns.regplot, scatter=False)
    assert True

def test_map_with_hue_categorical_dtype(iris_data):
    """Test that PairGrid.map works with hue as a categorical dtype Series."""
    iris_cat = iris_data.copy()
    iris_cat["species"] = iris_cat["species"].astype("category")
    g = sns.PairGrid(iris_cat, y_vars=["sepal_length", "sepal_width"], 
                     x_vars=["petal_length", "petal_width"])
    g.map(sns.scatterplot, hue=iris_cat["species"])
    g.map(sns.regplot, scatter=False)
    assert True

def test_map_with_hue_simple_data(simple_data):
    """Test that PairGrid.map works with a simple DataFrame and hue."""
    g = sns.PairGrid(simple_data, y_vars=["y"], x_vars=["x"])
    g.map(sns.scatterplot, hue=simple_data["hue"])
    g.map(sns.regplot, scatter=False)
    assert True

def test_map_with_hue_and_multiple_plots(iris_data):
    """Test that PairGrid.map works with hue and multiple different plot types."""
    g = sns.PairGrid(iris_data, y_vars=["sepal_length", "sepal_width"], 
                     x_vars=["petal_length", "petal_width"])
    g.map(sns.scatterplot, hue=iris_data["species"])
    g.map(sns.kdeplot, hue=iris_data["species"])
    assert True

def test_map_with_hue_and_no_regression(iris_data):
    """Test that PairGrid.map works with hue and only scatterplot."""
    g = sns.PairGrid(iris_data, y_vars=["sepal_length", "sepal_width"], 
                     x_vars=["petal_length", "petal_width"])
    g.map(sns.scatterplot, hue=iris_data["species"])
    assert True

def test_map_with_hue_and_different_vars(iris_data):
    """Test that PairGrid.map works with hue and different variable selections."""
    g = sns.PairGrid(iris_data, y_vars=["sepal_length"], 
                     x_vars=["petal_length", "petal_width", "sepal_width"])
    g.map(sns.scatterplot, hue=iris_data["species"])
    g.map(sns.regplot, scatter=False)
    assert True

def test_map_with_hue_and_single_var(iris_data):
    """Test that PairGrid.map works with hue and single x and y variables."""
    g = sns.PairGrid(iris_data, y_vars=["sepal_length"], 
                     x_vars=["petal_length"])
    g.map(sns.scatterplot, hue=iris_data["species"])
    g.map(sns.regplot, scatter=False)
    assert True
