import requests
import urllib3
import idna
import chardet
import sys
import unittest


class TestPackagesAttributeAccess(unittest.TestCase):
    """Regression tests for requests.packages attribute access.

    These tests verify that the packages module correctly exposes
    urllib3, idna, and chardet as attributes, as expected by the
    documented API. The buggy version fails to assign the imported
    modules to locals(), causing AttributeError on access.
    """

    def test_can_access_urllib3_attribute(self):
        """Access requests.packages.urllib3 should succeed."""
        # This should not raise AttributeError
        requests.packages.urllib3

    def test_can_access_idna_attribute(self):
        """Access requests.packages.idna should succeed."""
        requests.packages.idna

    def test_can_access_chardet_attribute(self):
        """Access requests.packages.chardet should succeed."""
        requests.packages.chardet

    def test_urllib3_identity_with_top_level_import(self):
        """requests.packages.urllib3 should be the same object as top-level urllib3."""
        self.assertIs(requests.packages.urllib3, urllib3)

    def test_idna_identity_with_top_level_import(self):
        """requests.packages.idna should be the same object as top-level idna."""
        self.assertIs(requests.packages.idna, idna)

    def test_chardet_identity_with_top_level_import(self):
        """requests.packages.chardet should be the same object as top-level chardet."""
        self.assertIs(requests.packages.chardet, chardet)

    def test_hasattr_urllib3(self):
        """hasattr(requests.packages, 'urllib3') should return True."""
        self.assertTrue(hasattr(requests.packages, 'urllib3'))

    def test_hasattr_idna(self):
        """hasattr(requests.packages, 'idna') should return True."""
        self.assertTrue(hasattr(requests.packages, 'idna'))

    def test_hasattr_chardet(self):
        """hasattr(requests.packages, 'chardet') should return True."""
        self.assertTrue(hasattr(requests.packages, 'chardet'))

    def test_urllib3_is_module(self):
        """requests.packages.urllib3 should be a module."""
        import types
        self.assertIsInstance(requests.packages.urllib3, types.ModuleType)

    def test_idna_is_module(self):
        """requests.packages.idna should be a module."""
        import types
        self.assertIsInstance(requests.packages.idna, types.ModuleType)

    def test_chardet_is_module(self):
        """requests.packages.chardet should be a module."""
        import types
        self.assertIsInstance(requests.packages.chardet, types.ModuleType)


if __name__ == '__main__':
    unittest.main()