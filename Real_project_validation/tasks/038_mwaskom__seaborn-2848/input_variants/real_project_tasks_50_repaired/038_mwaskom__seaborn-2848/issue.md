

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
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from seaborn import scatterplot
from seaborn._oldcore import categorical_order


class TestScatterPlotter:

    def test_hue_order(self, long_df):
        order = categorical_order(long_df["a"])
        unused = order.pop()
        ax = scatterplot(data=long_df, x="x", y="y", hue="a", hue_order=order)
        points = ax.collections[0]
        assert (points.get_facecolors()[long_df["a"] == unused] == 0).all()
        assert [t.get_text() for t in ax.legend_.texts] == order
END_PREVIOUS_GENERATED_TEST

BEGIN_FIXED_VERSION_FAILURE_OUTPUT

==================================== ERRORS ====================================
________ ERROR collecting tests/testcopilot_generated/test_generated.py ________
tests/testcopilot_generated/test_generated.py:6: in <module>
    import seaborn as sns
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


END_FIXED_VERSION_FAILURE_OUTPUT

BEGIN_BUGGY_VERSION_OUTPUT

==================================== ERRORS ====================================
________ ERROR collecting tests/testcopilot_generated/test_generated.py ________
tests/testcopilot_generated/test_generated.py:6: in <module>
    import seaborn as sns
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
1 error in 0.95s


END_BUGGY_VERSION_OUTPUT

