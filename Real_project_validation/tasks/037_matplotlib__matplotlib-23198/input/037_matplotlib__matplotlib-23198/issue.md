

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
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend import Legend


def test_legend_ncol_keyword():
    """Test that legend() accepts ncol keyword argument (old spelling)."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label='test')
    leg = ax.legend(ncol=2)
    assert leg is not None
    assert hasattr(leg, '_ncols'), "Legend should have _ncols attribute"
    assert leg._ncols == 2, f"Expected _ncols=2, got {leg._ncols}"


def test_legend_ncols_keyword():
    """Test that legend() accepts ncols keyword argument (new spelling)."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label='test')
    leg = ax.legend(ncols=3)
    assert leg is not None
    assert hasattr(leg, '_ncols'), "Legend should have _ncols attribute"
    assert leg._ncols == 3, f"Expected _ncols=3, got {leg._ncols}"


def test_legend_default_ncols():
    """Test that legend() defaults to 1 column when no ncol/ncols given."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label='test')
    leg = ax.legend()
    assert leg is not None
    assert hasattr(leg, '_ncols'), "Legend should have _ncols attribute"
    assert leg._ncols == 1, f"Expected default _ncols=1, got {leg._ncols}"


def test_figure_legend_ncol():
    """Test that fig.legend() accepts ncol keyword argument."""
    fig = plt.figure()
    leg = fig.legend(['a', 'b', 'c'], ncol=2)
    assert leg is not None
    assert hasattr(leg, '_ncols'), "Legend should have _ncols attribute"
    assert leg._ncols == 2, f"Expected _ncols=2, got {leg._ncols}"


def test_figure_legend_ncols():
    """Test that fig.legend() accepts ncols keyword argument."""
    fig = plt.figure()
    leg = fig.legend(['a', 'b', 'c'], ncols=3)
    assert leg is not None
    assert hasattr(leg, '_ncols'), "Legend should have _ncols attribute"
    assert leg._ncols == 3, f"Expected _ncols=3, got {leg._ncols}"


def test_legend_ncols_layout():
    """Test that ncols=3 actually creates 3 columns in the legend."""
    fig, ax = plt.subplots()
    labels = ['a', 'b', 'c', 'd', 'e', 'f']
    for i, label in enumerate(labels):
        ax.plot([0, 1], [0, 1], label=label)
    leg = ax.legend(ncols=3)
    assert leg is not None
    assert hasattr(leg, '_ncols'), "Legend should have _ncols attribute"
    assert leg._ncols == 3, f"Expected _ncols=3, got {leg._ncols}"


def test_legend_set_ncols():
    """Test that set_ncols method exists and updates the number of columns."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label='test')
    leg = ax.legend(ncol=2)
    assert hasattr(leg, 'set_ncols'), "Legend should have set_ncols method"
    leg.set_ncols(4)
    assert leg._ncols == 4, f"Expected _ncols=4 after set_ncols, got {leg._ncols}"
END_PREVIOUS_GENERATED_TEST

BEGIN_FIXED_VERSION_FAILURE_OUTPUT
.F..F..                                                                  [100%]
=================================== FAILURES ===================================
__________________________ test_legend_ncols_keyword ___________________________

    def test_legend_ncols_keyword():
        """Test that legend() accepts ncols keyword argument (new spelling)."""
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1], label='test')
        leg = ax.legend(ncols=3)
        assert leg is not None
        assert hasattr(leg, '_ncols'), "Legend should have _ncols attribute"
>       assert leg._ncols == 3, f"Expected _ncols=3, got {leg._ncols}"
E       AssertionError: Expected _ncols=3, got 1
E       assert 1 == 3
E        +  where 1 = <matplotlib.legend.Legend object at 0x75e1d28a6170>._ncols

tests/testcopilot_generated/test_generated.py:25: AssertionError
___________________________ test_figure_legend_ncols ___________________________

    def test_figure_legend_ncols():
        """Test that fig.legend() accepts ncols keyword argument."""
        fig = plt.figure()
        leg = fig.legend(['a', 'b', 'c'], ncols=3)
        assert leg is not None
        assert hasattr(leg, '_ncols'), "Legend should have _ncols attribute"
>       assert leg._ncols == 3, f"Expected _ncols=3, got {leg._ncols}"
E       AssertionError: Expected _ncols=3, got 1
E       assert 1 == 3
E        +  where 1 = <matplotlib.legend.Legend object at 0x75e1d26dd8d0>._ncols

tests/testcopilot_generated/test_generated.py:53: AssertionError
=========================== short test summary info ============================
FAILED tests/testcopilot_generated/test_generated.py::test_legend_ncols_keyword
FAILED tests/testcopilot_generated/test_generated.py::test_figure_legend_ncols
2 failed, 5 passed in 0.77s


END_FIXED_VERSION_FAILURE_OUTPUT

BEGIN_BUGGY_VERSION_OUTPUT
.F..F..                                                                  [100%]
=================================== FAILURES ===================================
__________________________ test_legend_ncols_keyword ___________________________

    def test_legend_ncols_keyword():
        """Test that legend() accepts ncols keyword argument (new spelling)."""
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1], label='test')
        leg = ax.legend(ncols=3)
        assert leg is not None
        assert hasattr(leg, '_ncols'), "Legend should have _ncols attribute"
>       assert leg._ncols == 3, f"Expected _ncols=3, got {leg._ncols}"
E       AssertionError: Expected _ncols=3, got 1
E       assert 1 == 3
E        +  where 1 = <matplotlib.legend.Legend object at 0x768d614a6110>._ncols

tests/testcopilot_generated/test_generated.py:25: AssertionError
___________________________ test_figure_legend_ncols ___________________________

    def test_figure_legend_ncols():
        """Test that fig.legend() accepts ncols keyword argument."""
        fig = plt.figure()
        leg = fig.legend(['a', 'b', 'c'], ncols=3)
        assert leg is not None
        assert hasattr(leg, '_ncols'), "Legend should have _ncols attribute"
>       assert leg._ncols == 3, f"Expected _ncols=3, got {leg._ncols}"
E       AssertionError: Expected _ncols=3, got 1
E       assert 1 == 3
E        +  where 1 = <matplotlib.legend.Legend object at 0x768d612dd870>._ncols

tests/testcopilot_generated/test_generated.py:53: AssertionError
=========================== short test summary info ============================
FAILED tests/testcopilot_generated/test_generated.py::test_legend_ncols_keyword
FAILED tests/testcopilot_generated/test_generated.py::test_figure_legend_ncols
2 failed, 5 passed in 0.77s


END_BUGGY_VERSION_OUTPUT

