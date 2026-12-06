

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
        assert ax1.get_ylim()[0] > ax2.get_ylim()[0]
        assert ax1.get_ylim()[1] < ax2.get_ylim()[1]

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
        assert ax1.get_ylim()[0] > ax2.get_ylim()[0]
        assert ax1.get_ylim()[1] < ax2.get_ylim()[1]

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
        assert ax1.get_ylim()[0] > ax2.get_ylim()[0]
        assert ax1.get_ylim()[1] < ax2.get_ylim()[1]

    def test_lmplot_sharey_false_single_facet(self):
        """Test sharey=False with a single facet (no error)."""
        df = pd.DataFrame({
            'x': [1, 2, 3],
            'y': [4, 5, 2],
            't': [1, 1, 1]
        })
        
        with pytest.warns(UserWarning):
            g = lm.lmplot(data=df, x='x', y='y', col='t', sharey=False)
        
        ax = g.axes.flat[0]
        assert ax.get_ylim()[0] < ax.get_ylim()[1]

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
        
        y_limits = [ax.get_ylim() for ax in g.axes.flat if ax is not None]
        unique_limits = set(y_limits)
        assert len(unique_limits) > 1

    def test_lmplot_sharey_false_similar_y_scales(self):
        """Test sharey=False with similar y scales across facets."""
        df = pd.DataFrame({
            'x': [1, 2, 3, 1, 2, 3],
            'y': [4, 5, 2, 6, 7, 3],
            't': [1, 1, 1, 2, 2, 2]
        })
        
        with pytest.warns(UserWarning):
            g = lm.lmplot(data=df, x='x', y='y', col='t', sharey=False)
        
        ax1, ax2 = g.axes.flat
        assert ax1.get_ylim() != ax2.get_ylim()

    def test_lmplot_facet_kws_sharey(self):
        """Test that facet_kws can be used to pass sharey."""
        df = pd.DataFrame({
            'x': [1, 2, 3, 1, 2, 3],
            'y': [4, 5, 2, 400, 500, 200],
            't': [1, 1, 1, 2, 2, 2]
        })
        
        g = lm.lmplot(data=df, x='x', y='y', col='t', facet_kws={'sharey': False})
        
        ax1, ax2 = g.axes.flat
        assert ax1.get_ylim()[0] > ax2.get_ylim()[0]
        assert ax1.get_ylim()[1] < ax2.get_ylim()[1]

    def test_lmplot_facet_kws_xlim(self):
        """Test that facet_kws can be used to pass xlim."""
        df = pd.DataFrame({
            'x': [1, 2, 3, 1, 2, 3],
            'y': [4, 5, 2, 400, 500, 200],
            't': [1, 1, 1, 2, 2, 2]
        })
        
        xlim = (-4, 20)
        g = lm.lmplot(data=df, x='x', y='y', col='t', facet_kws={'xlim': xlim})
        
        for ax in g.axes.flat:
            assert ax.get_xlim() == xlim
END_PREVIOUS_GENERATED_TEST

BEGIN_FIXED_VERSION_FAILURE_OUTPUT

==================================== ERRORS ====================================
________ ERROR collecting tests/testcopilot_generated/test_generated.py ________
tests/testcopilot_generated/test_generated.py:8: in <module>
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
1 error in 1.78s


END_FIXED_VERSION_FAILURE_OUTPUT

BEGIN_BUGGY_VERSION_OUTPUT

==================================== ERRORS ====================================
________ ERROR collecting tests/testcopilot_generated/test_generated.py ________
tests/testcopilot_generated/test_generated.py:8: in <module>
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
1 error in 1.92s


END_BUGGY_VERSION_OUTPUT

