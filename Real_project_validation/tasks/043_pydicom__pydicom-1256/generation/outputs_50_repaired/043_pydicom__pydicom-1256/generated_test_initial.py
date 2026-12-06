import unittest
from unittest.mock import patch, MagicMock
import sys
import os

# Add the path to the module under test
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'build_tools', 'sphinx'))

from github_link import _linkcode_resolve, make_linkcode_resolve


class TestLinkcodeResolve(unittest.TestCase):
    """Test the _linkcode_resolve function for various edge cases."""

    def test_domain_not_py_or_pyx(self):
        """Test that non-py/pyx domains return None."""
        result = _linkcode_resolve(
            'js',
            {'module': 'os', 'fullname': 'path'},
            package='os',
            url_fmt='http://example.com/{revision}/{package}/{path}#L{lineno}',
            revision='abc123'
        )
        self.assertIsNone(result)

    def test_empty_module_or_fullname(self):
        """Test that empty module or fullname returns None."""
        result = _linkcode_resolve(
            'py',
            {'module': '', 'fullname': ''},
            package='os',
            url_fmt='http://example.com/{revision}/{package}/{path}#L{lineno}',
            revision='abc123'
        )
        self.assertIsNone(result)

    def test_nonexistent_module(self):
        """Test that importing a nonexistent module raises ImportError."""
        with self.assertRaises(ImportError):
            _linkcode_resolve(
                'py',
                {'module': 'nonexistent_module', 'fullname': 'SomeClass'},
                package='os',
                url_fmt='http://example.com/{revision}/{package}/{path}#L{lineno}',
                revision='abc123'
            )

    def test_nonexistent_attribute(self):
        """Test that a nonexistent attribute causes a NameError after AttributeError."""
        with self.assertRaises(NameError):
            _linkcode_resolve(
                'py',
                {'module': 'os', 'fullname': 'NonExistentClass'},
                package='os',
                url_fmt='http://example.com/{revision}/{package}/{path}#L{lineno}',
                revision='abc123'
            )

    def test_inspect_getsourcefile_exception(self):
        """Test that an exception in inspect.getsourcefile is handled."""
        with patch('inspect.getsourcefile', side_effect=TypeError("test error")):
            result = _linkcode_resolve(
                'py',
                {'module': 'os', 'fullname': 'path'},
                package='os',
                url_fmt='http://example.com/{revision}/{package}/{path}#L{lineno}',
                revision='abc123'
            )
            self.assertIsNone(result)

    def test_inspect_getsourcefile_returns_none(self):
        """Test that when getsourcefile returns None, fallback is tried."""
        with patch('inspect.getsourcefile', return_value=None):
            result = _linkcode_resolve(
                'py',
                {'module': 'os', 'fullname': 'path'},
                package='os',
                url_fmt='http://example.com/{revision}/{package}/{path}#L{lineno}',
                revision='abc123'
            )
            self.assertIsNone(result)

    def test_inspect_getsourcelines_exception(self):
        """Test that an exception in getsourcelines returns URL without lineno."""
        with patch('inspect.getsourcelines', side_effect=OSError("test error")):
            result = _linkcode_resolve(
                'py',
                {'module': 'os', 'fullname': 'path'},
                package='os',
                url_fmt='http://example.com/{revision}/{package}/{path}#L{lineno}',
                revision='abc123'
            )
            self.assertIsNotNone(result)
            self.assertIn('#L', result)

    def test_revision_is_none(self):
        """Test that when revision is None, function returns None."""
        result = _linkcode_resolve(
            'py',
            {'module': 'os', 'fullname': 'path'},
            package='os',
            url_fmt='http://example.com/{revision}/{package}/{path}#L{lineno}',
            revision=None
        )
        self.assertIsNone(result)

    def test_make_linkcode_resolve_with_none_revision(self):
        """Test that make_linkcode_resolve returns a function that returns None when git fails."""
        with patch('github_link._get_git_revision', return_value=None):
            resolve_func = make_linkcode_resolve('os', 'http://example.com/{revision}/{package}/{path}#L{lineno}')
            result = resolve_func('py', {'module': 'os', 'fullname': 'path'})
            self.assertIsNone(result)


if __name__ == '__main__':
    unittest.main()