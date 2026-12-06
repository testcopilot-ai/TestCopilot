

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
import xarray as xr
import pytest

requires_cftime = pytest.mark.skipif(
    not hasattr(xr, "cftime_range"), reason="cftime not installed"
)


@requires_cftime
def test_interp_cftime_long_range():
    """Test interpolation with cftime coordinates using a long time range
    that previously caused a TypeError due to overflow in timedelta conversion."""
    times = xr.cftime_range("0001", periods=3, freq="500Y")
    da = xr.DataArray(range(3), dims=["time"], coords=[times])
    result = da.interp(time=["0002-05-01"])
    assert result is not None
    assert result.sizes["time"] == 1


@requires_cftime
def test_interp_cftime_standard_calendar():
    """Test interpolation with cftime coordinates using a standard calendar
    and moderate time range that should work correctly."""
    times = xr.cftime_range("2000", periods=5, freq="7D", calendar="standard")
    da = xr.DataArray(range(5), dims=["time"], coords=[times])
    result = da.interp(time=["2000-01-10"])
    assert result is not None
    assert result.sizes["time"] == 1


@requires_cftime
def test_interp_cftime_non_standard_calendar():
    """Test interpolation with cftime coordinates using a non-standard calendar
    and a long time range."""
    times = xr.cftime_range("0001", periods=3, freq="500Y", calendar="360_day")
    da = xr.DataArray(range(3), dims=["time"], coords=[times])
    result = da.interp(time=["0002-05-01"])
    assert result is not None
    assert result.sizes["time"] == 1


@requires_cftime
def test_interp_cftime_out_of_range():
    """Test interpolation with cftime coordinates where the target time is
    outside the range of the source times."""
    times = xr.cftime_range("0001", periods=3, freq="500Y")
    da = xr.DataArray(range(3), dims=["time"], coords=[times])
    result = da.interp(time=["3000-01-01"])
    assert result is not None
    assert result.sizes["time"] == 1


@requires_cftime
def test_interp_cftime_exact_match():
    """Test interpolation with cftime coordinates where the target time
    exactly matches one of the source times."""
    times = xr.cftime_range("0001", periods=3, freq="500Y")
    da = xr.DataArray(range(3), dims=["time"], coords=[times])
    result = da.interp(time=["0001-01-01"])
    assert result is not None
    assert result.sizes["time"] == 1
    np.testing.assert_allclose(result.values, [0])


@requires_cftime
def test_interp_cftime_multiple_targets():
    """Test interpolation with cftime coordinates using multiple target times."""
    times = xr.cftime_range("0001", periods=3, freq="500Y")
    da = xr.DataArray(range(3), dims=["time"], coords=[times])
    result = da.interp(time=["0002-05-01", "0003-01-01"])
    assert result is not None
    assert result.sizes["time"] == 2


@requires_cftime
def test_interp_cftime_dataset():
    """Test interpolation with cftime coordinates using a Dataset."""
    times = xr.cftime_range("0001", periods=3, freq="500Y")
    ds = xr.Dataset({"var": ("time", range(3))}, coords={"time": times})
    result = ds.interp(time=["0002-05-01"])
    assert result is not None
    assert result.sizes["time"] == 1


@requires_cftime
def test_interp_cftime_very_large_offset():
    """Test interpolation with cftime coordinates where the source times
    have a very large offset (e.g., year 1) and the target time is also
    in the distant past."""
    times = xr.cftime_range("0001", periods=3, freq="1000Y")
    da = xr.DataArray(range(3), dims=["time"], coords=[times])
    result = da.interp(time=["0002-05-01"])
    assert result is not None
    assert result.sizes["time"] == 1
END_PREVIOUS_GENERATED_TEST

BEGIN_FIXED_VERSION_FAILURE_OUTPUT

==================================== ERRORS ====================================
________ ERROR collecting tests/testcopilot_generated/test_generated.py ________
ImportError while importing test module '[LOCAL_PATH_OMITTED]'.
Hint: make sure your test modules/packages have valid Python names.
Traceback:
../../../../miniconda3/envs/furqan_env/lib/python3.10/importlib/__init__.py:126: in import_module
    return _bootstrap._gcd_import(name[level:], package, level)
tests/testcopilot_generated/test_generated.py:2: in <module>
    import xarray as xr
xarray/__init__.py:8: in <module>
    from .core.alignment import align, broadcast
xarray/core/alignment.py:13: in <module>
    from .variable import IndexVariable, Variable
xarray/core/variable.py:15: in <module>
    from . import arithmetic, common, dtypes, duck_array_ops, indexing, nputils, ops, utils
xarray/core/common.py:22: in <module>
    from . import dtypes, duck_array_ops, formatting, formatting_html, ops
xarray/core/formatting_html.py:6: in <module>
    import pkg_resources
E   ModuleNotFoundError: No module named 'pkg_resources'
=============================== warnings summary ===============================
../../../../miniconda3/envs/furqan_env/lib/python3.10/site-packages/_pytest/config/__init__.py:1373
  [LOCAL_PATH_OMITTED] PytestConfigWarning: Unknown config option: env
  
    self._warn_or_fail_if_strict(f"Unknown config option: {key}\n")

xarray/core/dask_array_compat.py:13
xarray/core/dask_array_compat.py:13
  [LOCAL_PATH_OMITTED] DeprecationWarning: distutils Version classes are deprecated. Use packaging.version instead.
    if LooseVersion(dask_version) >= LooseVersion("2.0.0"):

xarray/core/dask_array_compat.py:100
xarray/core/dask_array_compat.py:100
  [LOCAL_PATH_OMITTED] DeprecationWarning: distutils Version classes are deprecated. Use packaging.version instead.
    if LooseVersion(dask_version) >= LooseVersion("2.8.1"):

xarray/core/dask_array_compat.py:137
xarray/core/dask_array_compat.py:137
  [LOCAL_PATH_OMITTED] DeprecationWarning: distutils Version classes are deprecated. Use packaging.version instead.
    if LooseVersion(dask_version) > LooseVersion("2.9.0"):

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
=========================== short test summary info ============================
ERROR tests/testcopilot_generated/test_generated.py
!!!!!!!!!!!!!!!!!!!! Interrupted: 1 error during collection !!!!!!!!!!!!!!!!!!!!
7 warnings, 1 error in 0.88s


END_FIXED_VERSION_FAILURE_OUTPUT

BEGIN_BUGGY_VERSION_OUTPUT

==================================== ERRORS ====================================
________ ERROR collecting tests/testcopilot_generated/test_generated.py ________
ImportError while importing test module '[LOCAL_PATH_OMITTED]'.
Hint: make sure your test modules/packages have valid Python names.
Traceback:
../../../../miniconda3/envs/furqan_env/lib/python3.10/importlib/__init__.py:126: in import_module
    return _bootstrap._gcd_import(name[level:], package, level)
tests/testcopilot_generated/test_generated.py:2: in <module>
    import xarray as xr
xarray/__init__.py:8: in <module>
    from .core.alignment import align, broadcast
xarray/core/alignment.py:13: in <module>
    from .variable import IndexVariable, Variable
xarray/core/variable.py:15: in <module>
    from . import arithmetic, common, dtypes, duck_array_ops, indexing, nputils, ops, utils
xarray/core/common.py:22: in <module>
    from . import dtypes, duck_array_ops, formatting, formatting_html, ops
xarray/core/formatting_html.py:6: in <module>
    import pkg_resources
E   ModuleNotFoundError: No module named 'pkg_resources'
=============================== warnings summary ===============================
../../../../miniconda3/envs/furqan_env/lib/python3.10/site-packages/_pytest/config/__init__.py:1373
  [LOCAL_PATH_OMITTED] PytestConfigWarning: Unknown config option: env
  
    self._warn_or_fail_if_strict(f"Unknown config option: {key}\n")

xarray/core/dask_array_compat.py:13
xarray/core/dask_array_compat.py:13
  [LOCAL_PATH_OMITTED] DeprecationWarning: distutils Version classes are deprecated. Use packaging.version instead.
    if LooseVersion(dask_version) >= LooseVersion("2.0.0"):

xarray/core/dask_array_compat.py:100
xarray/core/dask_array_compat.py:100
  [LOCAL_PATH_OMITTED] DeprecationWarning: distutils Version classes are deprecated. Use packaging.version instead.
    if LooseVersion(dask_version) >= LooseVersion("2.8.1"):

xarray/core/dask_array_compat.py:137
xarray/core/dask_array_compat.py:137
  [LOCAL_PATH_OMITTED] DeprecationWarning: distutils Version classes are deprecated. Use packaging.version instead.
    if LooseVersion(dask_version) > LooseVersion("2.9.0"):

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
=========================== short test summary info ============================
ERROR tests/testcopilot_generated/test_generated.py
!!!!!!!!!!!!!!!!!!!! Interrupted: 1 error during collection !!!!!!!!!!!!!!!!!!!!
7 warnings, 1 error in 0.87s


END_BUGGY_VERSION_OUTPUT

