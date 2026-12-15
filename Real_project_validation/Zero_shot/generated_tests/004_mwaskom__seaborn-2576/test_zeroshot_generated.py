import pytest
import pandas as pd
import numpy as np
import matplotlib as mpl
from distutils.version import LooseVersion
import seaborn as sns
from seaborn import regression as lm


class TestLmplotSharey:
    """Tests for lmplot sharey=False bug."""

    def test_lmplot_sharey_false_rescales_axes(self):
        """Test that sharey=False allows different y-limits per facet."""
        df = pd.DataFrame({
            'x': [1, 2, 3, 1, 2, 3],
            'y': [4, 5, 2, 400, 500, 200],
            't': [1, 1, 1, 2, 2, 2]
        })
        
        with pytest.warns(UserWarning):
            g = sns.lmplot(data=df, x='x', y='y', col='t', sharey=False)
        
        ax1, ax2 = g.axes.flat
        # The y-limits should be different because data ranges are different
        assert ax1.get_ylim() != ax2.get_ylim(), (
            "sharey=False should allow different y-limits per facet"
        )

    def test_lmplot_sharey_false_with_sharex_false(self):
        """Test that sharey=False works when also specifying sharex=False."""
        df = pd.DataFrame({
            'x': [1, 2, 3, 1, 2, 3],
            'y': [4, 5, 2, 400, 500, 200],
            't': [1, 1, 1, 2, 2, 2]
        })
        
        with pytest.warns(UserWarning):
            g = sns.lmplot(data=df, x='x', y='y', col='t', 
                          sharex=False, sharey=False)
        
        ax1, ax2 = g.axes.flat
        # Both x and y limits should be different
        assert ax1.get_xlim() != ax2.get_xlim(), (
            "sharex=False should allow different x-limits per facet"
        )
        assert ax1.get_ylim() != ax2.get_ylim(), (
            "sharey=False should allow different y-limits per facet"
        )

    def test_lmplot_sharey_true_keeps_same_ylim(self):
        """Test that sharey=True (default) keeps same y-limits."""
        df = pd.DataFrame({
            'x': [1, 2, 3, 1, 2, 3],
            'y': [4, 5, 2, 400, 500, 200],
            't': [1, 1, 1, 2, 2, 2]
        })
        
        g = sns.lmplot(data=df, x='x', y='y', col='t', sharey=True)
        
        ax1, ax2 = g.axes.flat
        # With sharey=True, y-limits should be the same
        assert ax1.get_ylim() == ax2.get_ylim(), (
            "sharey=True should keep same y-limits across facets"
        )


class TestLmplotFacetKws:
    """Tests for lmplot facet_kws parameter."""

    def test_lmplot_facet_kws_xlim(self):
        """Test that facet_kws can pass xlim to FacetGrid."""
        tips = sns.load_dataset('tips')
        
        xlim = (0, 80)
        g = sns.lmplot(
            x="total_bill", y="tip", col="smoker", data=tips,
            truncate=False, facet_kws={"xlim": xlim}
        )
        
        for ax in g.axes.flat:
            assert ax.get_xlim() == xlim, (
                f"Expected xlim {xlim}, got {ax.get_xlim()}"
            )

    def test_lmplot_facet_kws_sharex(self):
        """Test that facet_kws can pass sharex to FacetGrid."""
        df = pd.DataFrame({
            'x': [1, 2, 3, 1, 2, 3],
            'y': [4, 5, 2, 400, 500, 200],
            't': [1, 1, 1, 2, 2, 2]
        })
        
        g = sns.lmplot(
            data=df, x='x', y='y', col='t',
            facet_kws={"sharex": False}
        )
        
        ax1, ax2 = g.axes.flat
        assert ax1.get_xlim() != ax2.get_xlim(), (
            "sharex=False via facet_kws should allow different x-limits"
        )

    def test_lmplot_facet_kws_sharey(self):
        """Test that facet_kws can pass sharey to FacetGrid."""
        df = pd.DataFrame({
            'x': [1, 2, 3, 1, 2, 3],
            'y': [4, 5, 2, 400, 500, 200],
            't': [1, 1, 1, 2, 2, 2]
        })
        
        g = sns.lmplot(
            data=df, x='x', y='y', col='t',
            facet_kws={"sharey": False}
        )
        
        ax1, ax2 = g.axes.flat
        assert ax1.get_ylim() != ax2.get_ylim(), (
            "sharey=False via facet_kws should allow different y-limits"
        )


class TestLmplotTruncate:
    """Tests for lmplot truncate behavior."""

    @pytest.mark.skipif(
        LooseVersion(mpl.__version__) < "3.4",
        reason="MPL bug #15967"
    )
    def test_lmplot_truncate_false_extends_lines(self):
        """Test that truncate=False extends regression lines to plot limits."""
        df = pd.DataFrame({
            'x': [1, 2, 3, 1, 2, 3],
            'y': [4, 5, 2, 400, 500, 200],
            't': [1, 1, 1, 2, 2, 2]
        })
        
        g = sns.lmplot(
            data=df, x='x', y='y', col='t',
            truncate=False, facet_kws={"sharex": True}
        )
        
        for ax in g.axes.flat:
            for line in ax.lines:
                xdata = line.get_xdata()
                # Regression line should extend to plot limits
                assert ax.get_xlim()[0] == xdata[0], (
                    "Line should start at left plot limit"
                )
                assert ax.get_xlim()[1] == xdata[-1], (
                    "Line should end at right plot limit"
                )

    def test_lmplot_truncate_true_limits_to_data(self):
        """Test that truncate=True limits regression lines to data range."""
        df = pd.DataFrame({
            'x': [1, 2, 3, 1, 2, 3],
            'y': [4, 5, 2, 400, 500, 200],
            't': [1, 1, 1, 2, 2, 2]
        })
        
        g = sns.lmplot(
            data=df, x='x', y='y', col='t',
            truncate=True, facet_kws={"sharex": True}
        )
        
        for ax in g.axes.flat:
            for line in ax.lines:
                xdata = line.get_xdata()
                # Regression line should be within data range
                assert xdata[0] >= df['x'].min(), (
                    "Line should start at or after data minimum"
                )
                assert xdata[-1] <= df['x'].max(), (
                    "Line should end at or before data maximum"
                )


class TestLmplotDeprecationWarnings:
    """Tests for deprecation warnings."""

    def test_lmplot_sharex_deprecation_warning(self):
        """Test that passing sharex directly raises deprecation warning."""
        df = pd.DataFrame({
            'x': [1, 2, 3, 1, 2, 3],
            'y': [4, 5, 2, 400, 500, 200],
            't': [1, 1, 1, 2, 2, 2]
        })
        
        with pytest.warns(UserWarning, match="sharex"):
            sns.lmplot(data=df, x='x', y='y', col='t', sharex=False)

    def test_lmplot_sharey_deprecation_warning(self):
        """Test that passing sharey directly raises deprecation warning."""
        df = pd.DataFrame({
            'x': [1, 2, 3, 1, 2, 3],
            'y': [4, 5, 2, 400, 500, 200],
            't': [1, 1, 1, 2, 2, 2]
        })
        
        with pytest.warns(UserWarning, match="sharey"):
            sns.lmplot(data=df, x='x', y='y', col='t', sharey=False)

    def test_lmplot_legend_out_deprecation_warning(self):
        """Test that passing legend_out directly raises deprecation warning."""
        df = pd.DataFrame({
            'x': [1, 2, 3, 1, 2, 3],
            'y': [4, 5, 2, 400, 500, 200],
            't': [1, 1, 1, 2, 2, 2]
        })
        
        with pytest.warns(UserWarning, match="legend_out"):
            sns.lmplot(data=df, x='x', y='y', col='t', hue='t', 
                      legend_out=False)