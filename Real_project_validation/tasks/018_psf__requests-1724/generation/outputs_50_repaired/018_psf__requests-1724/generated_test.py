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

    def test_unicode_method_name_does_not_raise(self):
        """Unicode method name should not cause UnicodeDecodeError when preparing request with binary data."""
        files = {'file': BytesIO(b'some binary data \xcf\x80')}
        # This should not raise UnicodeDecodeError during preparation
        req = requests.Request(method=u'POST', url=u'http://httpbin.org/post', files=files)
        prep = req.prepare()
        # Verify the method is a native string (not unicode)
        self.assertIsInstance(prep.method, str)
        self.assertEqual(prep.method, 'POST')

    def test_unicode_method_name_via_session_prepare(self):
        """Unicode method via Session should not raise UnicodeDecodeError during preparation."""
        files = {'file': BytesIO(b'some binary data \xcf\x80')}
        with requests.Session() as s:
            req = requests.Request(method=u'POST', url=u'http://httpbin.org/post', files=files)
            prep = s.prepare_request(req)
            self.assertIsInstance(prep.method, str)
            self.assertEqual(prep.method, 'POST')

    def test_unicode_method_name_get_prepare(self):
        """Unicode method for GET should not raise UnicodeDecodeError during preparation."""
        req = requests.Request(method=u'GET', url=u'http://httpbin.org/get')
        prep = req.prepare()
        self.assertIsInstance(prep.method, str)
        self.assertEqual(prep.method, 'GET')

    def test_unicode_method_name_lowercase_prepare(self):
        """Lowercase unicode method should be uppercased to native string during preparation."""
        req = requests.Request(method=u'post', url=u'http://httpbin.org/post', data={'key': 'value'})
        prep = req.prepare()
        self.assertIsInstance(prep.method, str)
        self.assertEqual(prep.method, 'POST')

    def test_unicode_method_name_with_data_prepare(self):
        """Unicode method with form data should not raise UnicodeDecodeError during preparation."""
        req = requests.Request(method=u'POST', url=u'http://httpbin.org/post', data={'key': 'value'})
        prep = req.prepare()
        self.assertIsInstance(prep.method, str)
        self.assertEqual(prep.method, 'POST')


if __name__ == '__main__':
    unittest.main()