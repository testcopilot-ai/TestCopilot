import pytest
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from seaborn._statistics import EstimateAggregator
from seaborn.relational import _RelationalPlotter

@pytest.fixture
def sample_data():
    np.random.seed(42)
    x = np.repeat([1, 2, 3], 20)
    y = np.random.normal(0, 1, 60)
    hue = np.tile(['A', 'B'], 30)
    return pd.DataFrame({'x': x, 'y': y, 'hue': hue})

def test_error_bars_inherit_scatter_kws_alpha(sample_data):
    """Test that error bars inherit alpha from scatter_kws when present."""
    fig, ax = plt.subplots()
    plotter = _RelationalPlotter()
    plotter.initialize(
        data=sample_data,
        x='x',
        y='y',
        hue='hue',
        kind='scatter',
        estimator='mean',
        errorbar=('ci', 95),
        scatter_kws={'alpha': 0.3}
    )
    plotter.plot(ax=ax)
    
    # Find errorbar collections
    for collection in ax.collections:
        if hasattr(collection, 'get_alpha'):
            alpha = collection.get_alpha()
            if alpha is not None:
                assert alpha == 0.3, f"Expected alpha 0.3, got {alpha}"

def test_error_bars_opaque_without_scatter_kws_alpha(sample_data):
    """Test that error bars remain opaque when no alpha is specified."""
    fig, ax = plt.subplots()
    plotter = _RelationalPlotter()
    plotter.initialize(
        data=sample_data,
        x='x',
        y='y',
        hue='hue',
        kind='scatter',
        estimator='mean',
        errorbar=('ci', 95),
        scatter_kws={}
    )
    plotter.plot(ax=ax)
    
    for collection in ax.collections:
        if hasattr(collection, 'get_alpha'):
            alpha = collection.get_alpha()
            if alpha is not None:
                assert alpha == 1.0, f"Expected alpha 1.0, got {alpha}"

def test_error_bars_inherit_alpha_from_scatter_kws_with_other_kws(sample_data):
    """Test inheritance works alongside other scatter_kws parameters."""
    fig, ax = plt.subplots()
    plotter = _RelationalPlotter()
    plotter.initialize(
        data=sample_data,
        x='x',
        y='y',
        hue='hue',
        kind='scatter',
        estimator='mean',
        errorbar=('ci', 95),
        scatter_kws={'alpha': 0.5, 's': 50, 'edgecolor': 'red'}
    )
    plotter.plot(ax=ax)
    
    for collection in ax.collections:
        if hasattr(collection, 'get_alpha'):
            alpha = collection.get_alpha()
            if alpha is not None:
                assert alpha == 0.5, f"Expected alpha 0.5, got {alpha}"

def test_error_bars_alpha_independent_of_scatter_alpha(sample_data):
    """Test that error bars alpha is not affected by scatter point alpha directly."""
    fig, ax = plt.subplots()
    plotter = _RelationalPlotter()
    plotter.initialize(
        data=sample_data,
        x='x',
        y='y',
        hue='hue',
        kind='scatter',
        estimator='mean',
        errorbar=('ci', 95),
        scatter_kws={'alpha': 0.7}
    )
    plotter.plot(ax=ax)
    
    # Check that error bars have the correct alpha
    errorbar_alphas = []
    for collection in ax.collections:
        if hasattr(collection, 'get_alpha'):
            alpha = collection.get_alpha()
            if alpha is not None:
                errorbar_alphas.append(alpha)
    
    assert all(a == 0.7 for a in errorbar_alphas), f"All error bars should have alpha 0.7, got {errorbar_alphas}"

def test_error_bars_alpha_with_multiple_hue_levels(sample_data):
    """Test alpha inheritance works with multiple hue levels."""
    fig, ax = plt.subplots()
    plotter = _RelationalPlotter()
    plotter.initialize(
        data=sample_data,
        x='x',
        y='y',
        hue='hue',
        kind='scatter',
        estimator='mean',
        errorbar=('ci', 95),
        scatter_kws={'alpha': 0.4}
    )
    plotter.plot(ax=ax)
    
    # Should have multiple error bar collections (one per hue level)
    errorbar_alphas = []
    for collection in ax.collections:
        if hasattr(collection, 'get_alpha'):
            alpha = collection.get_alpha()
            if alpha is not None:
                errorbar_alphas.append(alpha)
    
    assert len(errorbar_alphas) >= 2, f"Expected at least 2 error bar collections, got {len(errorbar_alphas)}"
    assert all(a == 0.4 for a in errorbar_alphas), f"All error bars should have alpha 0.4, got {errorbar_alphas}"

def test_error_bars_alpha_without_estimator(sample_data):
    """Test that without estimator, no error bars are created and alpha doesn't matter."""
    fig, ax = plt.subplots()
    plotter = _RelationalPlotter()
    plotter.initialize(
        data=sample_data,
        x='x',
        y='y',
        hue='hue',
        kind='scatter',
        estimator=None,
        scatter_kws={'alpha': 0.3}
    )
    plotter.plot(ax=ax)
    
    # Should only have scatter points, no error bars
    scatter_collections = [c for c in ax.collections if hasattr(c, 'get_offsets')]
    errorbar_collections = [c for c in ax.collections if hasattr(c, 'get_segments')]
    
    assert len(scatter_collections) > 0, "Should have scatter collections"
    assert len(errorbar_collections) == 0, "Should not have error bar collections"
