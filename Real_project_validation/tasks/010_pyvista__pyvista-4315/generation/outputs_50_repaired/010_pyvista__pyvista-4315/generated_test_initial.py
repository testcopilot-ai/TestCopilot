import inspect
import warnings
from unittest import TestCase
from unittest.mock import patch

from pyvista._deprecate_positional_args import _deprecate_positional_args, _MAX_POSITIONAL_ARGS
from pyvista.core.errors import PyVistaDeprecationWarning


class TestDeprecatePositionalArgs(TestCase):
    def test_decorator_not_needed(self):
        """Scenario 1: Decorator applied when n_positional <= allowed."""
        with self.assertRaises(RuntimeError) as cm:
            @_deprecate_positional_args(allowed=['a'])
            def func(a, b):
                pass
        self.assertIn("not necessary and can be removed", str(cm.exception))

    def test_allowed_not_a_parameter(self):
        """Scenario 2: allowed contains name not in function signature."""
        with self.assertRaises(ValueError) as cm:
            @_deprecate_positional_args(allowed=['x'])
            def func(a, b, c, d, e):
                pass
        self.assertIn("is not a parameter", str(cm.exception))

    def test_allowed_wrong_order(self):
        """Scenario 3: allowed list order differs from signature order."""
        with self.assertRaises(ValueError) as cm:
            @_deprecate_positional_args(allowed=['c', 'a'])
            def func(a, b, c, d, e):
                pass
        self.assertIn("not in the same order", str(cm.exception))

    def test_allowed_is_keyword_only(self):
        """Scenario 4: allowed contains a keyword-only parameter."""
        with self.assertRaises(ValueError) as cm:
            @_deprecate_positional_args(allowed=['a'])
            def func(*, a, b, c, d, e):
                pass
        self.assertIn("already keyword-only", str(cm.exception))

    def test_n_allowed_too_small(self):
        """Scenario 5: n_allowed <= _MAX_POSITIONAL_ARGS."""
        with self.assertRaises(ValueError) as cm:
            @_deprecate_positional_args(n_allowed=2)
            def func(a, b, c, d, e):
                pass
        self.assertIn(f"must be greater than {_MAX_POSITIONAL_ARGS}", str(cm.exception))

    def test_warning_before_version(self):
        """Scenario 6: Warning issued when version < target."""
        with patch('pyvista._deprecate_positional_args.version_info', (0, 40)):
            @_deprecate_positional_args(version=(0, 50), allowed=['a'])
            def func(a, b, c, d, e):
                return a + b + c + d + e

            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                result = func(1, 2, 3, 4, 5)
                self.assertEqual(result, 15)
                self.assertEqual(len(w), 1)
                self.assertTrue(issubclass(w[0].category, PyVistaDeprecationWarning))
                self.assertIn("must be passed as keyword argument", str(w[0].message))

    def test_error_after_version(self):
        """Scenario 7: RuntimeError raised when version >= target."""
        with patch('pyvista._deprecate_positional_args.version_info', (0, 50)):
            @_deprecate_positional_args(version=(0, 50), allowed=['a'])
            def func(a, b, c, d, e):
                return a + b + c + d + e

            with self.assertRaises(RuntimeError) as cm:
                func(1, 2, 3, 4, 5)
            self.assertIn("Positional arguments are no longer allowed", str(cm.exception))

    def test_default_allowed_none(self):
        """Scenario 8: Default allowed=None and n_allowed=None works correctly."""
        @_deprecate_positional_args()
        def func(a, b, c, d, e):
            return a + b + c + d + e

        # With default, only first 3 positional args are allowed
        with patch('pyvista._deprecate_positional_args.version_info', (0, 40)):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                result = func(1, 2, 3, 4, 5)
                self.assertEqual(result, 15)
                self.assertEqual(len(w), 1)
                self.assertIn("must be passed as keyword argument", str(w[0].message))