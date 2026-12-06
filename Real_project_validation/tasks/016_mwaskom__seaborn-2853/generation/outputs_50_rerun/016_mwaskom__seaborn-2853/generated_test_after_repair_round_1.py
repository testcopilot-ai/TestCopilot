import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from seaborn import regression as lm
from seaborn import utils
import unittest


class TestRegressionPlots(unittest.TestCase):
    """Regression tests for regplot x_estimator alpha inheritance bug."""

    @classmethod
    def setUpClass(cls):
        cls.df = pd.DataFrame({
            "x": np.random.uniform(0, 10, 100),
            "y": np.random.normal(5, 1, 100),
        })

    def test_regplot_scatter_kws_alpha_bars_opaque(self):
        """Test that error bars from x_estimator do NOT inherit scatter_kws alpha."""
        alpha = 0.3
        f, ax = plt.subplots()
        ax = lm.regplot(
            x="x", y="y", data=self.df,
            x_bins=5, fit_reg=False,
            scatter_kws={"alpha": alpha}
        )
        for line in ax.lines:
            # Error bars should remain opaque (alpha=1.0), not inherit alpha
            self.assertEqual(
                line.get_alpha(), 1.0,
                f"Error bar line should have alpha=1.0, got {line.get_alpha()}"
            )
        plt.close(f)

    def test_regplot_scatter_kws_alpha_1_0_bars_opaque(self):
        """Test that error bars remain opaque when scatter_kws alpha=1.0."""
        f, ax = plt.subplots()
        ax = lm.regplot(
            x="x", y="y", data=self.df,
            x_bins=5, fit_reg=False,
            scatter_kws={"alpha": 1.0}
        )
        for line in ax.lines:
            self.assertEqual(
                line.get_alpha(), 1.0,
                f"Error bar line should have alpha=1.0, got {line.get_alpha()}"
            )
        plt.close(f)

    def test_regplot_no_scatter_kws_bars_opaque(self):
        """Test that error bars are opaque by default (no scatter_kws)."""
        f, ax = plt.subplots()
        ax = lm.regplot(
            x="x", y="y", data=self.df,
            x_bins=5, fit_reg=False,
        )
        for line in ax.lines:
            self.assertEqual(
                line.get_alpha(), 1.0,
                f"Error bar line should have alpha=1.0, got {line.get_alpha()}"
            )
        plt.close(f)

    def test_regplot_scatter_kws_alpha_0_5_bars_opaque(self):
        """Test that error bars remain opaque when scatter_kws alpha=0.5."""
        f, ax = plt.subplots()
        ax = lm.regplot(
            x="x", y="y", data=self.df,
            x_bins=5, fit_reg=False,
            scatter_kws={"alpha": 0.5}
        )
        for line in ax.lines:
            self.assertEqual(
                line.get_alpha(), 1.0,
                f"Error bar line should have alpha=1.0, got {line.get_alpha()}"
            )
        plt.close(f)

    def test_regplot_scatter_kws_color_and_alpha_bars_opaque(self):
        """Test that error bars remain opaque with color and alpha in scatter_kws."""
        f, ax = plt.subplots()
        ax = lm.regplot(
            x="x", y="y", data=self.df,
            x_bins=5, fit_reg=False,
            scatter_kws={"color": "red", "alpha": 0.4}
        )
        for line in ax.lines:
            self.assertEqual(
                line.get_alpha(), 1.0,
                f"Error bar line should have alpha=1.0, got {line.get_alpha()}"
            )
        plt.close(f)

    def test_regplot_scatter_alpha_bars_opaque(self):
        """Test that scatter points get alpha but error bars remain opaque."""
        alpha = 0.2
        f, ax = plt.subplots()
        ax = lm.regplot(
            x="x", y="y", data=self.df,
            x_bins=5, fit_reg=False,
            scatter_kws={"alpha": alpha}
        )
        # Scatter points should have the specified alpha
        self.assertEqual(
            ax.collections[0]._alpha, alpha,
            f"Scatter points should have alpha={alpha}, got {ax.collections[0]._alpha}"
        )
        # Error bars should remain opaque
        for line in ax.lines:
            self.assertEqual(
                line.get_alpha(), 1.0,
                f"Error bar line should have alpha=1.0, got {line.get_alpha()}"
            )
        plt.close(f)

    def test_regplot_fit_reg_true_bars_opaque(self):
        """Test that error bars remain opaque even with fit_reg=True."""
        f, ax = plt.subplots()
        ax = lm.regplot(
            x="x", y="y", data=self.df,
            x_bins=5, fit_reg=True,
            scatter_kws={"alpha": 0.6}
        )
        for line in ax.lines:
            self.assertEqual(
                line.get_alpha(), 1.0,
                f"Error bar line should have alpha=1.0, got {line.get_alpha()}"
            )
        plt.close(f)

    def test_regplot_specific_axes_bars_opaque(self):
        """Test that error bars remain opaque on a specific Axes object."""
        f, ax = plt.subplots()
        ax = lm.regplot(
            x="x", y="y", data=self.df,
            x_bins=5, fit_reg=False,
            scatter_kws={"alpha": 0.7},
            ax=ax
        )
        for line in ax.lines:
            self.assertEqual(
                line.get_alpha(), 1.0,
                f"Error bar line should have alpha=1.0, got {line.get_alpha()}"
            )
        plt.close(f)