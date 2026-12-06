# -*- coding: utf-8 -*-
import os
import sys
import unittest

# Add the project root to the path so we can import requests
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import requests


class TestUnicodeMethodName(unittest.TestCase):
    """Regression tests for Unicode method names causing UnicodeDecodeError."""

    def test_unicode_method_name_post_with_files(self):
        """POST with Unicode method and binary file data should not raise UnicodeDecodeError."""
        test_file = os.path.join(os.path.dirname(__file__), 'test_requests.py')
        with open(test_file, 'rb') as f:
            files = {'file': f}
            r = requests.request(method=u'POST', url=u'http://httpbin.org/post', files=files)
            self.assertEqual(r.status_code, 200)

    def test_unicode_method_name_get(self):
        """GET with Unicode method string should succeed."""
        r = requests.request(method=u'GET', url=u'http://httpbin.org/get')
        self.assertEqual(r.status_code, 200)

    def test_unicode_method_name_post_no_files(self):
        """POST with Unicode method and no files should succeed."""
        r = requests.request(method=u'POST', url=u'http://httpbin.org/post', data={'key': 'value'})
        self.assertEqual(r.status_code, 200)

    def test_unicode_method_name_lowercase(self):
        """Unicode method string that is not uppercase should still work."""
        r = requests.request(method=u'post', url=u'http://httpbin.org/post', data={'key': 'value'})
        self.assertEqual(r.status_code, 200)

    def test_unicode_method_name_via_session(self):
        """Unicode method via Session.request() should succeed."""
        test_file = os.path.join(os.path.dirname(__file__), 'test_requests.py')
        with open(test_file, 'rb') as f:
            files = {'file': f}
            with requests.Session() as s:
                r = s.request(method=u'POST', url=u'http://httpbin.org/post', files=files)
                self.assertEqual(r.status_code, 200)

    def test_unicode_method_name_with_bytesio(self):
        """Unicode method with BytesIO file-like object should succeed."""
        from io import BytesIO
        files = {'file': BytesIO(b'some binary data \xcf\x80')}
        r = requests.request(method=u'POST', url=u'http://httpbin.org/post', files=files)
        self.assertEqual(r.status_code, 200)


if __name__ == '__main__':
    unittest.main()