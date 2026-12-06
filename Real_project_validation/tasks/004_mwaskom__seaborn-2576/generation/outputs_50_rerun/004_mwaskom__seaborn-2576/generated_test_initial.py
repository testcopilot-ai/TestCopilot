import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import pytest
import warnings

from seaborn import regression as lm


class TestLmplotSharey:
    """Regression tests for lmplot sharey parameter."""

    def test_lmplot_sharey_false_different_y_scales(self):
        """Test that sharey=False allows different y-axis limits per facet."""
        df = pd.DataFrame({
            'x': [1, 2, 3, 1, 2, 3],
            'y': [4, 5, 2, 400, 500, 200],
            't': [1, 1, 1, 2, 2, 2]
        })
        
        with pytest.warns(UserWarning):
            g = lm.lmplot(data=df, x='x', y='y', col='t', sharey=False)
        
        ax1, ax2 = g.axes.flat
        # The y-limits should be different because the data has very different scales
        assert ax1.get_ylim()[0] != ax2.get_ylim()[0] or ax1.get_ylim()[1] != ax2.get_ylim()[1], \
            "y-axis limits should differ when sharey=False and data has different scales"

    def test_lmplot_sharey_false_sharex_false(self):
        """Test that sharey=False works with sharex=False."""
        df = pd.DataFrame({
            'x': [1, 2, 3, 1, 2, 3],
            'y': [4, 5, 2, 400, 500, 200],
            't': [1, 1, 1, 2, 2, 2]
        })
        
        with pytest.warns(UserWarning):
            g = lm.lmplot(data=df, x='x', y='y', col='t', sharex=False, sharey=False)
        
        ax1, ax2 = g.axes.flat
        # Both x and y limits should differ
        assert ax1.get_ylim()[0] != ax2.get_ylim()[0] or ax1.get_ylim()[1] != ax2.get_ylim()[1], \
            "y-axis limits should differ when sharey=False"
        assert ax1.get_xlim()[0] != ax2.get_xlim()[0] or ax1.get_xlim()[1] != ax2.get_xlim()[1], \
            "x-axis limits should differ when sharex=False"

    def test_lmplot_sharey_false_different_x_scales(self):
        """Test sharey=False with different x scales across facets."""
        df = pd.DataFrame({
            'x': [1, 2, 3, 100, 200, 300],
            'y': [4, 5, 2, 400, 500, 200],
            't': [1, 1, 1, 2, 2, 2]
        })
        
        with pytest.warns(UserWarning):
            g = lm.lmplot(data=df, x='x', y='y', col='t', sharey=False)
        
        ax1, ax2 = g.axes.flat
        # y-limits should differ even when x scales also differ
        assert ax1.get_ylim()[0] != ax2.get_ylim()[0] or ax1.get_ylim()[1] != ax2.get_ylim()[1], \
            "y-axis limits should differ when sharey=False"

    def test_lmplot_sharey_false_similar_y_scales(self):
        """Test sharey=False with similar y scales across facets."""
        df = pd.DataFrame({
            'x': [1, 2, 3, 1, 2, 3],
            'y': [4, 5, 2, 5, 6, 3],
            't': [1, 1, 1, 2, 2, 2]
        })
        
        with pytest.warns(UserWarning):
            g = lm.lmplot(data=df, x='x', y='y', col='t', sharey=False)
        
        ax1, ax2 = g.axes.flat
        # The limits should not be forced to be identical
        # They may be similar because the data is similar, but should not be exactly the same
        # due to different data ranges
        assert ax1.get_ylim() != ax2.get_ylim(), \
            "y-axis limits should not be forced to be identical when sharey=False"

    def test_lmplot_sharey_false_single_facet(self):
        """Test sharey=False with a single facet (no error)."""
        df = pd.DataFrame({
            'x': [1, 2, 3],
            'y': [4, 5, 2],
            't': [1, 1, 1]
        })
        
        # Should not raise any error
        with pytest.warns(UserWarning):
            g = lm.lmplot(data=df, x='x', y='y', col='t', sharey=False)
        
        ax = g.axes.flat[0]
        # Should have reasonable y-limits
        assert ax.get_ylim()[0] < ax.get_ylim()[1], "y-axis limits should be valid"

    def test_lmplot_sharey_false_row_col(self):
        """Test sharey=False with both row and col faceting."""
        df = pd.DataFrame({
            'x': [1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3],
            'y': [4, 5, 2, 400, 500, 200, 10, 11, 9, 1000, 1100, 900],
            'r': ['a', 'a', 'a', 'a', 'a', 'a', 'b', 'b', 'b', 'b', 'b', 'b'],
            'c': ['x', 'x', 'x', 'y', 'y', 'y', 'x', 'x', 'x', 'y', 'y', 'y']
        })
        
        with pytest.warns(UserWarning):
            g = lm.lmplot(data=df, x='x', y='y', row='r', col='c', sharey=False)
        
        # Check that at least some facets have different y-limits
        y_limits = [ax.get_ylim() for ax in g.axes.flat if ax is not None]
        unique_limits = set(y_limits)
        assert len(unique_limits) > 1, \
            "y-axis limits should differ between facets when sharey=False"