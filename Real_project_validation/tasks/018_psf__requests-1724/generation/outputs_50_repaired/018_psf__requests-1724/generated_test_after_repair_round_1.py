# -*- coding: utf-8 -*-
import os
import sys
import unittest
from io import BytesIO

# Add the project root to the path so we can import requests
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import requests


class TestUnicodeMethodName(unittest.TestCase):
    """Regression tests for Unicode method names causing UnicodeDecodeError."""

    def test_unicode_method_name_does_not_raise_unicode_error(self):
        """Unicode method name should not cause UnicodeDecodeError when preparing request with binary data."""
        # This test verifies that the method is converted to a native string
        # before being used, preventing UnicodeDecodeError in httplib.
        # We test the preparation step to avoid network dependency.
        files = {'file': BytesIO(b'some binary data \xcf\x80')}
        req = requests.Request(method=u'POST', url=u'http://httpbin.org/post', files=files)
        # This should not raise UnicodeDecodeError
        prepared = req.prepare()
        # Verify the method is a native string (not unicode)
        self.assertIsInstance(prepared.method, str)
        self.assertEqual(prepared.method, 'POST')

    def test_unicode_method_name_via_session_preparation(self):
        """Unicode method via Session should not cause UnicodeDecodeError when preparing request."""
        files = {'file': BytesIO(b'some binary data \xcf\x80')}
        with requests.Session() as s:
            req = requests.Request(method=u'POST', url=u'http://httpbin.org/post', files=files)
            prepared = s.prepare_request(req)
            # This should not raise UnicodeDecodeError
            self.assertIsInstance(prepared.method, str)
            self.assertEqual(prepared.method, 'POST')

    def test_unicode_method_name_get_preparation(self):
        """Unicode method name for GET should be converted to native string."""
        req = requests.Request(method=u'GET', url=u'http://httpbin.org/get')
        prepared = req.prepare()
        self.assertIsInstance(prepared.method, str)
        self.assertEqual(prepared.method, 'GET')

    def test_unicode_method_name_lowercase_preparation(self):
        """Lowercase unicode method name should be uppercased and converted to native string."""
        req = requests.Request(method=u'post', url=u'http://httpbin.org/post', data={'key': 'value'})
        prepared = req.prepare()
        self.assertIsInstance(prepared.method, str)
        self.assertEqual(prepared.method, 'POST')


if __name__ == '__main__':
    unittest.main()