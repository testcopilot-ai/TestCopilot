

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
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize


def test_tripcolor_clim_flat():
    """Test that tripcolor respects clim with default shading (flat)."""
    np.random.seed(19680801)
    a, b, c = np.random.rand(10), np.random.rand(10), np.random.rand(10)
    fig, ax = plt.subplots()
    clim = (0.25, 0.75)
    collection = ax.tripcolor(a, b, c, clim=clim)
    norm = collection.norm
    assert norm.vmin == clim[0] and norm.vmax == clim[1], \
        f"Expected clim {clim}, got vmin={norm.vmin}, vmax={norm.vmax}"
    plt.close(fig)


def test_tripcolor_clim_gouraud():
    """Test that tripcolor respects clim with gouraud shading."""
    np.random.seed(19680801)
    a, b, c = np.random.rand(10), np.random.rand(10), np.random.rand(10)
    fig, ax = plt.subplots()
    clim = (0.1, 0.9)
    collection = ax.tripcolor(a, b, c, clim=clim, shading='gouraud')
    norm = collection.norm
    assert norm.vmin == clim[0] and norm.vmax == clim[1], \
        f"Expected clim {clim}, got vmin={norm.vmin}, vmax={norm.vmax}"
    plt.close(fig)


def test_tripcolor_vmin_vmax():
    """Test that tripcolor respects vmin/vmax."""
    np.random.seed(19680801)
    a, b, c = np.random.rand(10), np.random.rand(10), np.random.rand(10)
    fig, ax = plt.subplots()
    vmin, vmax = 0.2, 0.8
    collection = ax.tripcolor(a, b, c, vmin=vmin, vmax=vmax)
    norm = collection.norm
    assert norm.vmin == vmin and norm.vmax == vmax, \
        f"Expected vmin={vmin}, vmax={vmax}, got vmin={norm.vmin}, vmax={norm.vmax}"
    plt.close(fig)


def test_tripcolor_norm():
    """Test that tripcolor respects an explicit norm."""
    np.random.seed(19680801)
    a, b, c = np.random.rand(10), np.random.rand(10), np.random.rand(10)
    fig, ax = plt.subplots()
    norm = Normalize(vmin=0.3, vmax=0.7)
    collection = ax.tripcolor(a, b, c, norm=norm)
    assert collection.norm is norm, "The norm object should be the same as passed"
    assert norm.vmin == 0.3 and norm.vmax == 0.7, \
        f"Expected vmin=0.3, vmax=0.7, got vmin={norm.vmin}, vmax={norm.vmax}"
    plt.close(fig)


def test_tripcolor_clim_with_norm():
    """Test that when both clim and norm are given, norm takes precedence."""
    np.random.seed(19680801)
    a, b, c = np.random.rand(10), np.random.rand(10), np.random.rand(10)
    fig, ax = plt.subplots()
    norm = Normalize(vmin=0.3, vmax=0.7)
    collection = ax.tripcolor(a, b, c, clim=(0.0, 0.5), norm=norm)
    assert collection.norm is norm, "The norm object should be the same as passed"
    assert norm.vmin == 0.3 and norm.vmax == 0.7, \
        "norm should not be overridden by clim"
    plt.close(fig)


def test_tripcolor_default_norm():
    """Test that tripcolor auto-scales norm to data range when no clim/vmin/vmax/norm given."""
    np.random.seed(19680801)
    a, b, c = np.random.rand(10), np.random.rand(10), np.random.rand(10)
    fig, ax = plt.subplots()
    collection = ax.tripcolor(a, b, c)
    norm = collection.norm
    assert norm.vmin == c.min() and norm.vmax == c.max(), \
        f"Expected vmin={c.min()}, vmax={c.max()}, got vmin={norm.vmin}, vmax={norm.vmax}"
    plt.close(fig)


def test_tripcolor_clim_mapping():
    """Test that clim actually affects the color mapping (values above clim are clipped)."""
    np.random.seed(19680801)
    a, b = np.random.rand(10), np.random.rand(10)
    c = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 0.1, 0.3, 0.5, 0.7])
    fig, ax = plt.subplots()
    clim = (0.0, 0.5)
    collection = ax.tripcolor(a, b, c, clim=clim)
    norm = collection.norm
    assert norm.vmin == 0.0 and norm.vmax == 0.5, \
        f"Expected clim (0.0, 0.5), got vmin={norm.vmin}, vmax={norm.vmax}"
    # Check that the array is correctly set
    assert collection.get_array() is not None
    plt.close(fig)
END_PREVIOUS_GENERATED_TEST

BEGIN_FIXED_VERSION_FAILURE_OUTPUT
....FF.                                                                  [100%]
=================================== FAILURES ===================================
________________________ test_tripcolor_clim_with_norm _________________________

    def test_tripcolor_clim_with_norm():
        """Test that when both clim and norm are given, norm takes precedence."""
        np.random.seed(19680801)
        a, b, c = np.random.rand(10), np.random.rand(10), np.random.rand(10)
        fig, ax = plt.subplots()
        norm = Normalize(vmin=0.3, vmax=0.7)
        collection = ax.tripcolor(a, b, c, clim=(0.0, 0.5), norm=norm)
        assert collection.norm is norm, "The norm object should be the same as passed"
>       assert norm.vmin == 0.3 and norm.vmax == 0.7, \
            "norm should not be overridden by clim"
E       AssertionError: norm should not be overridden by clim
E       assert (0.0 == 0.3)
E        +  where 0.0 = <matplotlib.colors.Normalize object at 0x7f34c36831f0>.vmin

tests/testcopilot_generated/test_generated.py:68: AssertionError
_________________________ test_tripcolor_default_norm __________________________

    def test_tripcolor_default_norm():
        """Test that tripcolor auto-scales norm to data range when no clim/vmin/vmax/norm given."""
        np.random.seed(19680801)
        a, b, c = np.random.rand(10), np.random.rand(10), np.random.rand(10)
        fig, ax = plt.subplots()
        collection = ax.tripcolor(a, b, c)
        norm = collection.norm
>       assert norm.vmin == c.min() and norm.vmax == c.max(), \
            f"Expected vmin={c.min()}, vmax={c.max()}, got vmin={norm.vmin}, vmax={norm.vmax}"
E       AssertionError: Expected vmin=0.13432538681304196, vmax=0.7998995281787147, got vmin=0.3837446981617712, vmax=0.5899659356537607
E       assert (0.3837446981617712 == 0.13432538681304196)
E        +  where 0.3837446981617712 = <matplotlib.colors.Normalize object at 0x7f34c36d9570>.vmin
E        +  and   0.13432538681304196 = <built-in method min of numpy.ndarray object at 0x7f34c389bab0>()
E        +    where <built-in method min of numpy.ndarray object at 0x7f34c389bab0> = array([0.65154547, 0.39680761, 0.54323939, 0.79989953, 0.72154473,\n       0.29536398, 0.16094588, 0.20612551, 0.13432539, 0.48060502]).min

tests/testcopilot_generated/test_generated.py:80: AssertionError
=========================== short test summary info ============================
FAILED tests/testcopilot_generated/test_generated.py::test_tripcolor_clim_with_norm
FAILED tests/testcopilot_generated/test_generated.py::test_tripcolor_default_norm
2 failed, 5 passed in 0.83s


END_FIXED_VERSION_FAILURE_OUTPUT

BEGIN_BUGGY_VERSION_OUTPUT
....FF.                                                                  [100%]
=================================== FAILURES ===================================
________________________ test_tripcolor_clim_with_norm _________________________

    def test_tripcolor_clim_with_norm():
        """Test that when both clim and norm are given, norm takes precedence."""
        np.random.seed(19680801)
        a, b, c = np.random.rand(10), np.random.rand(10), np.random.rand(10)
        fig, ax = plt.subplots()
        norm = Normalize(vmin=0.3, vmax=0.7)
        collection = ax.tripcolor(a, b, c, clim=(0.0, 0.5), norm=norm)
        assert collection.norm is norm, "The norm object should be the same as passed"
>       assert norm.vmin == 0.3 and norm.vmax == 0.7, \
            "norm should not be overridden by clim"
E       AssertionError: norm should not be overridden by clim
E       assert (0.0 == 0.3)
E        +  where 0.0 = <matplotlib.colors.Normalize object at 0x7739df9f31f0>.vmin

tests/testcopilot_generated/test_generated.py:68: AssertionError
_________________________ test_tripcolor_default_norm __________________________

    def test_tripcolor_default_norm():
        """Test that tripcolor auto-scales norm to data range when no clim/vmin/vmax/norm given."""
        np.random.seed(19680801)
        a, b, c = np.random.rand(10), np.random.rand(10), np.random.rand(10)
        fig, ax = plt.subplots()
        collection = ax.tripcolor(a, b, c)
        norm = collection.norm
>       assert norm.vmin == c.min() and norm.vmax == c.max(), \
            f"Expected vmin={c.min()}, vmax={c.max()}, got vmin={norm.vmin}, vmax={norm.vmax}"
E       AssertionError: Expected vmin=0.13432538681304196, vmax=0.7998995281787147, got vmin=0.3837446981617712, vmax=0.5899659356537607
E       assert (0.3837446981617712 == 0.13432538681304196)
E        +  where 0.3837446981617712 = <matplotlib.colors.Normalize object at 0x7739dfa4d570>.vmin
E        +  and   0.13432538681304196 = <built-in method min of numpy.ndarray object at 0x7739dfcabab0>()
E        +    where <built-in method min of numpy.ndarray object at 0x7739dfcabab0> = array([0.65154547, 0.39680761, 0.54323939, 0.79989953, 0.72154473,\n       0.29536398, 0.16094588, 0.20612551, 0.13432539, 0.48060502]).min

tests/testcopilot_generated/test_generated.py:80: AssertionError
=========================== short test summary info ============================
FAILED tests/testcopilot_generated/test_generated.py::test_tripcolor_clim_with_norm
FAILED tests/testcopilot_generated/test_generated.py::test_tripcolor_default_norm
2 failed, 5 passed in 0.82s


END_BUGGY_VERSION_OUTPUT

