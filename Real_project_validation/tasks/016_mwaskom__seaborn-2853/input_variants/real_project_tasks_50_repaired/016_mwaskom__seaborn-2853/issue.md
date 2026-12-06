

---

STRICT RERUN REQUIREMENTS:

1. Generate only standalone Python regression tests.
2. Do not import imaginary modules such as task_app, app, main, solution, or tools.* unless they visibly exist in the repository.
3. Do not invent application factories, endpoints, Celery apps, or helper modules.
4. Do not write files into source directories, call git, call subprocess, or modify production code.
5. Test only public observable behavior: return values, exceptions, warnings, rendered output, status code, parsed result, object state, or public API behavior.
6. Do not assert private implementation details unless the issue explicitly requires it.
7. The test must be specific enough to fail on the buggy checkout and pass on the fixed checkout.
8. Prefer minimal focused tests over broad scenario collections.
9. Keep imports minimal and valid for the checked-out repository.
10. If unsure, use only public APIs shown in the repository source or issue.


---

TEST REPAIR INSTRUCTIONS:

The previous generated test was invalid. Repair it.

Validation rule:
A repaired test is accepted only if the SAME test:
1. FAILS on the buggy checkout.
2. PASSES on the fixed checkout after applying the official patch.

Important rules:
1. Generate only a standalone Python regression test file.
2. Do not import imaginary modules such as task_app, app, main, solution, or tools.* unless they visibly exist in the repository.
3. Do not invent Flask apps, Celery apps, endpoints, files, helper modules, or fixtures.
4. Do not call subprocess, git, shell commands, network, apply_patch, or modify production code.
5. Do not test private implementation details unless the issue explicitly requires it.
6. Use public observable behavior only: returned value, raised exception, warning, parsed output, HTTP status code, public object state, rendered output, or public API behavior.
7. Do not create a weak test that passes on both buggy and fixed versions.
8. Prefer one focused regression test over many broad tests.
9. If the previous test failed on the fixed version, correct the assertion or imports.
10. The output must be only valid Python test code.

BEGIN_PREVIOUS_GENERATED_TEST
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from seaborn import regression as lm
import unittest


class TestRegressionPlots(unittest.TestCase):
    """Regression tests for regplot x_estimator alpha inheritance bug."""

    @classmethod
    def setUpClass(cls):
        cls.df = pd.DataFrame({
            "x": np.random.uniform(0, 10, 100),
            "y": np.random.normal(5, 1, 100),
        })

    def test_regplot_scatter_kws_alpha_bars_inherit(self):
        """Test that error bars from x_estimator inherit scatter_kws alpha."""
        alpha = 0.3
        f, ax = plt.subplots()
        ax = lm.regplot(
            x="x", y="y", data=self.df,
            x_bins=5, fit_reg=False,
            scatter_kws={"alpha": alpha}
        )
        for line in ax.lines:
            self.assertEqual(
                line.get_alpha(), alpha,
                f"Error bar line should have alpha={alpha}, got {line.get_alpha()}"
            )
        plt.close(f)

    def test_regplot_scatter_kws_alpha_1_0_bars_inherit(self):
        """Test that error bars inherit alpha when scatter_kws alpha=1.0."""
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

    def test_regplot_no_scatter_kws_bars_default(self):
        """Test that error bars have default alpha when no scatter_kws."""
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

    def test_regplot_scatter_kws_alpha_0_5_bars_inherit(self):
        """Test that error bars inherit alpha when scatter_kws alpha=0.5."""
        f, ax = plt.subplots()
        ax = lm.regplot(
            x="x", y="y", data=self.df,
            x_bins=5, fit_reg=False,
            scatter_kws={"alpha": 0.5}
        )
        for line in ax.lines:
            self.assertEqual(
                line.get_alpha(), 0.5,
                f"Error bar line should have alpha=0.5, got {line.get_alpha()}"
            )
        plt.close(f)

    def test_regplot_scatter_kws_color_and_alpha_bars_inherit(self):
        """Test that error bars inherit alpha with color and alpha in scatter_kws."""
        f, ax = plt.subplots()
        ax = lm.regplot(
            x="x", y="y", data=self.df,
            x_bins=5, fit_reg=False,
            scatter_kws={"color": "red", "alpha": 0.4}
        )
        for line in ax.lines:
            self.assertEqual(
                line.get_alpha(), 0.4,
                f"Error bar line should have alpha=0.4, got {line.get_alpha()}"
            )
        plt.close(f)

    def test_regplot_scatter_alpha_bars_inherit(self):
        """Test that scatter points and error bars both get alpha."""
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
        # Error bars should also have the specified alpha
        for line in ax.lines:
            self.assertEqual(
                line.get_alpha(), alpha,
                f"Error bar line should have alpha={alpha}, got {line.get_alpha()}"
            )
        plt.close(f)

    def test_regplot_fit_reg_true_bars_inherit(self):
        """Test that error bars inherit alpha even with fit_reg=True."""
        f, ax = plt.subplots()
        ax = lm.regplot(
            x="x", y="y", data=self.df,
            x_bins=5, fit_reg=True,
            scatter_kws={"alpha": 0.6}
        )
        for line in ax.lines:
            self.assertEqual(
                line.get_alpha(), 0.6,
                f"Error bar line should have alpha=0.6, got {line.get_alpha()}"
            )
        plt.close(f)

    def test_regplot_specific_axes_bars_inherit(self):
        """Test that error bars inherit alpha on a specific Axes object."""
        f, ax = plt.subplots()
        ax = lm.regplot(
            x="x", y="y", data=self.df,
            x_bins=5, fit_reg=False,
            scatter_kws={"alpha": 0.7},
            ax=ax
        )
        for line in ax.lines:
            self.assertEqual(
                line.get_alpha(), 0.7,
                f"Error bar line should have alpha=0.7, got {line.get_alpha()}"
            )
        plt.close(f)
END_PREVIOUS_GENERATED_TEST

BEGIN_FIXED_VERSION_FAILURE_OUTPUT

==================================== ERRORS ====================================
________ ERROR collecting tests/testcopilot_generated/test_generated.py ________
tests/testcopilot_generated/test_generated.py:4: in <module>
    from seaborn import regression as lm
seaborn/__init__.py:9: in <module>
    from .matrix import *  # noqa: F401,F403
seaborn/matrix.py:16: in <module>
    from . import cm
seaborn/cm.py:1582: in <module>
    mpl_cm.register_cmap(_name, _cmap)
E   AttributeError: module 'matplotlib.cm' has no attribute 'register_cmap'
=========================== short test summary info ============================
ERROR tests/testcopilot_generated/test_generated.py - AttributeError: module ...
!!!!!!!!!!!!!!!!!!!! Interrupted: 1 error during collection !!!!!!!!!!!!!!!!!!!!
1 error in 0.99s


END_FIXED_VERSION_FAILURE_OUTPUT

BEGIN_BUGGY_VERSION_OUTPUT

==================================== ERRORS ====================================
________ ERROR collecting tests/testcopilot_generated/test_generated.py ________
tests/testcopilot_generated/test_generated.py:4: in <module>
    from seaborn import regression as lm
seaborn/__init__.py:9: in <module>
    from .matrix import *  # noqa: F401,F403
seaborn/matrix.py:16: in <module>
    from . import cm
seaborn/cm.py:1582: in <module>
    mpl_cm.register_cmap(_name, _cmap)
E   AttributeError: module 'matplotlib.cm' has no attribute 'register_cmap'
=========================== short test summary info ============================
ERROR tests/testcopilot_generated/test_generated.py - AttributeError: module ...
!!!!!!!!!!!!!!!!!!!! Interrupted: 1 error during collection !!!!!!!!!!!!!!!!!!!!
1 error in 1.00s


END_BUGGY_VERSION_OUTPUT

