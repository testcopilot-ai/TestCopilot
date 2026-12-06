import unittest
from unittest.mock import patch, MagicMock
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'build_tools', 'sphinx'))

from github_link import _linkcode_resolve


class TestLinkcodeResolve(unittest.TestCase):
    """Regression tests for _linkcode_resolve function."""

    def test_undefined_length_element_handling(self):
        """Test that DataElement with undefined length is handled gracefully."""
        mock_module = MagicMock()
        mock_module.__file__ = '/fake/path/module.py'

        class MockDataElement:
            is_undefined_length = True

        mock_module.DataElement = MockDataElement

        with patch('builtins.__import__', return_value=mock_module):
            result = _linkcode_resolve(
                'py',
                {'module': 'test_module', 'fullname': 'DataElement.is_undefined_length'},
                package='test_package',
                url_fmt='http://example.com/{revision}/{package}/{path}#L{lineno}',
                revision='abc123'
            )
            self.assertIsNone(result)

    def test_valid_python_object_resolution(self):
        """Test that valid Python objects return a valid URL."""
        mock_module = MagicMock()
        mock_module.__file__ = '/fake/path/test_module.py'

        class MockClass:
            pass

        mock_module.MockClass = MockClass

        with patch('builtins.__import__', return_value=mock_module), \
             patch('inspect.getsourcefile', return_value='/fake/path/test_module.py'), \
             patch('os.path.relpath', return_value='test_module.py'), \
             patch('inspect.getsourcelines', return_value=([], 10)):

            result = _linkcode_resolve(
                'py',
                {'module': 'test_module', 'fullname': 'MockClass'},
                package='test_package',
                url_fmt='http://example.com/{revision}/{package}/{path}#L{lineno}',
                revision='abc123'
            )

            self.assertIsNotNone(result)
            self.assertIn('abc123', result)
            self.assertIn('test_module.py', result)
            self.assertIn('#L10', result)

    def test_unsupported_domain_returns_none(self):
        """Test that unsupported domains return None."""
        result = _linkcode_resolve(
            'pyx',
            {'module': 'test_module', 'fullname': 'TestClass'},
            package='test_package',
            url_fmt='http://example.com/{revision}/{package}/{path}#L{lineno}',
            revision='abc123'
        )
        self.assertIsNone(result)

    def test_empty_module_or_fullname_returns_none(self):
        """Test that empty module or fullname returns None."""
        result = _linkcode_resolve(
            'py',
            {'module': '', 'fullname': ''},
            package='test_package',
            url_fmt='http://example.com/{revision}/{package}/{path}#L{lineno}',
            revision='abc123'
        )
        self.assertIsNone(result)

    def test_import_error_handling(self):
        """Test that ImportError is handled gracefully."""
        with patch('builtins.__import__', side_effect=ImportError("Module not found")):
            result = _linkcode_resolve(
                'py',
                {'module': 'nonexistent_module', 'fullname': 'SomeClass'},
                package='test_package',
                url_fmt='http://example.com/{revision}/{package}/{path}#L{lineno}',
                revision='abc123'
            )
            self.assertIsNone(result)

    def test_sourcefile_not_found_returns_none(self):
        """Test that when source file cannot be determined, function returns None."""
        mock_module = MagicMock()
        mock_module.__file__ = '/fake/path/test_module.py'

        class MockClass:
            __module__ = 'test_module'

        mock_module.MockClass = MockClass

        with patch('builtins.__import__', return_value=mock_module), \
             patch('inspect.getsourcefile', return_value=None), \
             patch('sys.modules', {'test_module': mock_module}):

            result = _linkcode_resolve(
                'py',
                {'module': 'test_module', 'fullname': 'MockClass'},
                package='test_package',
                url_fmt='http://example.com/{revision}/{package}/{path}#L{lineno}',
                revision='abc123'
            )
            self.assertIsNone(result)

    def test_package_path_resolution(self):
        """Test that package path resolution works correctly."""
        mock_module = MagicMock()
        mock_module.__file__ = '/fake/path/test_module.py'

        mock_package = MagicMock()
        mock_package.__file__ = '/fake/path/__init__.py'

        class MockClass:
            pass

        mock_module.MockClass = MockClass

        with patch('builtins.__import__', side_effect=lambda x, fromlist=None:
                   mock_package if x == 'test_package' else mock_module), \
             patch('inspect.getsourcefile', return_value='/fake/path/test_module.py'), \
             patch('os.path.relpath', return_value='test_module.py'), \
             patch('inspect.getsourcelines', return_value=([], 10)):

            result = _linkcode_resolve(
                'py',
                {'module': 'test_module', 'fullname': 'MockClass'},
                package='test_package',
                url_fmt='http://example.com/{revision}/{package}/{path}#L{lineno}',
                revision='abc123'
            )

            self.assertIsNotNone(result)
            self.assertIn('test_module.py', result)

    def test_sourcelines_exception_handling(self):
        """Test that exception in getsourcelines is handled."""
        mock_module = MagicMock()
        mock_module.__file__ = '/fake/path/test_module.py'

        mock_package = MagicMock()
        mock_package.__file__ = '/fake/path/__init__.py'

        class MockClass:
            pass

        mock_module.MockClass = MockClass

        with patch('builtins.__import__', side_effect=lambda x, fromlist=None:
                   mock_package if x == 'test_package' else mock_module), \
             patch('inspect.getsourcefile', return_value='/fake/path/test_module.py'), \
             patch('os.path.relpath', return_value='test_module.py'), \
             patch('inspect.getsourcelines', side_effect=Exception("Cannot get source lines")):

            result = _linkcode_resolve(
                'py',
                {'module': 'test_module', 'fullname': 'MockClass'},
                package='test_package',
                url_fmt='http://example.com/{revision}/{package}/{path}#L{lineno}',
                revision='abc123'
            )

            self.assertIsNotNone(result)
            self.assertIn('test_module.py', result)
            self.assertNotIn('#L', result)


if __name__ == '__main__':
    unittest.main()