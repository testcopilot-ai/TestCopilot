import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from seaborn import regression as lm
from seaborn import utils
import unittest

class TestRegplotScatterKwsAlphaRegression(unittest.TestCase):
    """Regression tests for x_estimator bars inheriting scatter_kws alpha."""

    @classmethod
    def setUpClass(cls):
        # Create a simple DataFrame for testing
        np.random.seed(42)
        cls.df = pd.DataFrame({
            "x": np.random.uniform(0, 10, 100),
            "y": np.random.uniform(0, 10, 100),
        })

    def test_error_bars_inherit_alpha_from_scatter_kws(self):
        """Scenario 1: Error bars should inherit alpha from scatter_kws."""
        f, ax = plt.subplots()
        alpha = 0.3
        ax = lm.regplot(x="x", y="y", data=self.df,
                        x_bins=5, fit_reg=False,
                        scatter_kws={"alpha": alpha})
        for line in ax.lines:
            self.assertEqual(line.get_alpha(), alpha,
                             "Error bar line should have alpha={}".format(alpha))
        plt.close(f)

    def test_error_bars_default_alpha_when_no_alpha_in_scatter_kws(self):
        """Scenario 2: Error bars should have default alpha (opaque) when no alpha provided."""
        f, ax = plt.subplots()
        ax = lm.regplot(x="x", y="y", data=self.df,
                        x_bins=5, fit_reg=False)
        for line in ax.lines:
            # Default alpha is None (opaque) or 1.0
            self.assertIn(line.get_alpha(), [None, 1.0],
                          "Error bar line should be opaque by default")
        plt.close(f)

    def test_error_bars_alpha_one_when_scatter_kws_alpha_one(self):
        """Scenario 3: Error bars should be fully opaque when alpha=1.0."""
        f, ax = plt.subplots()
        alpha = 1.0
        ax = lm.regplot(x="x", y="y", data=self.df,
                        x_bins=5, fit_reg=False,
                        scatter_kws={"alpha": alpha})
        for line in ax.lines:
            self.assertEqual(line.get_alpha(), alpha,
                             "Error bar line should have alpha=1.0")
        plt.close(f)

    def test_error_bars_alpha_zero_when_scatter_kws_alpha_zero(self):
        """Scenario 4: Error bars should be fully transparent when alpha=0.0."""
        f, ax = plt.subplots()
        alpha = 0.0
        ax = lm.regplot(x="x", y="y", data=self.df,
                        x_bins=5, fit_reg=False,
                        scatter_kws={"alpha": alpha})
        for line in ax.lines:
            self.assertEqual(line.get_alpha(), alpha,
                             "Error bar line should have alpha=0.0")
        plt.close(f)

    def test_error_bars_alpha_with_custom_color(self):
        """Scenario 5: Error bars should have specified color and alpha."""
        f, ax = plt.subplots()
        alpha = 0.5
        color = "red"
        ax = lm.regplot(x="x", y="y", data=self.df,
                        x_bins=5, fit_reg=False,
                        scatter_kws={"alpha": alpha, "color": color})
        for line in ax.lines:
            self.assertEqual(line.get_alpha(), alpha,
                             "Error bar line should have alpha={}".format(alpha))
        plt.close(f)

    def test_error_bars_alpha_with_hue(self):
        """Scenario 6: Error bars should inherit alpha even with hue mapping."""
        # Create data with a hue variable
        df_hue = self.df.copy()
        df_hue["hue"] = np.random.choice(["a", "b"], size=len(df_hue))
        f, ax = plt.subplots()
        alpha = 0.4
        ax = lm.regplot(x="x", y="y", data=df_hue,
                        x_bins=5, fit_reg=False,
                        scatter_kws={"alpha": alpha})
        for line in ax.lines:
            self.assertEqual(line.get_alpha(), alpha,
                             "Error bar line should have alpha={}".format(alpha))
        plt.close(f)

    def test_error_bars_alpha_with_top_level_color(self):
        """Scenario 7: Error bars should have alpha from scatter_kws even with top-level color."""
        f, ax = plt.subplots()
        alpha = 0.6
        color = "blue"
        ax = lm.regplot(x="x", y="y", data=self.df,
                        x_bins=5, fit_reg=False,
                        color=color,
                        scatter_kws={"alpha": alpha})
        for line in ax.lines:
            self.assertEqual(line.get_alpha(), alpha,
                             "Error bar line should have alpha={}".format(alpha))
        plt.close(f)

    def test_error_bars_alpha_with_marker_in_scatter_kws(self):
        """Scenario 8: Error bars should have alpha even when marker is in scatter_kws."""
        f, ax = plt.subplots()
        alpha = 0.7
        ax = lm.regplot(x="x", y="y", data=self.df,
                        x_bins=5, fit_reg=False,
                        scatter_kws={"alpha": alpha, "marker": "x"})
        for line in ax.lines:
            self.assertEqual(line.get_alpha(), alpha,
                             "Error bar line should have alpha={}".format(alpha))
        plt.close(f)