# -*- coding: utf-8 -*-
import os
import sys
import unittest

# Add the project root to the path so we can import requests
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import requests
from requests.compat import builtin_str


class TestUnicodeMethodName(unittest.TestCase):
    """Regression tests for Unicode method names causing UnicodeDecodeError."""

    def test_unicode_method_name_post_with_files(self):
        """Scenario 1: POST with Unicode method and binary file data."""
        # Use a real file that exists in the project
        test_file = os.path.join(os.path.dirname(__file__), 'test_requests.py')
        with open(test_file, 'rb') as f:
            files = {'file': f}
            # This should not raise UnicodeDecodeError
            r = requests.request(method=u'POST', url=u'http://httpbin.org/post', files=files)
            self.assertEqual(r.status_code, 200)

    def test_unicode_method_name_get(self):
        """Scenario 2: GET with Unicode method string."""
        r = requests.request(method=u'GET', url=u'http://httpbin.org/get')
        self.assertEqual(r.status_code, 200)

    def test_unicode_method_name_post_no_files(self):
        """Scenario 3: POST with Unicode method and no files."""
        r = requests.request(method=u'POST', url=u'http://httpbin.org/post', data={'key': 'value'})
        self.assertEqual(r.status_code, 200)

    def test_unicode_method_name_lowercase(self):
        """Scenario 4: Unicode method string that is not uppercase."""
        r = requests.request(method=u'post', url=u'http://httpbin.org/post', data={'key': 'value'})
        self.assertEqual(r.status_code, 200)

    def test_unicode_method_name_with_unicode_url(self):
        """Scenario 5: Unicode method and URL with non-ASCII characters."""
        r = requests.request(method=u'GET', url=u'http://httpbin.org/get?name=\xe9')
        self.assertEqual(r.status_code, 200)

    def test_unicode_method_name_with_custom_headers(self):
        """Scenario 6: Unicode method with non-ASCII custom headers."""
        headers = {'X-Custom': u'caf\xe9'}
        r = requests.request(method=u'POST', url=u'http://httpbin.org/post', headers=headers, data={'key': 'value'})
        self.assertEqual(r.status_code, 200)

    def test_unicode_method_name_via_session(self):
        """Scenario 7: Unicode method via Session.request()."""
        test_file = os.path.join(os.path.dirname(__file__), 'test_requests.py')
        with open(test_file, 'rb') as f:
            files = {'file': f}
            with requests.Session() as s:
                r = s.request(method=u'POST', url=u'http://httpbin.org/post', files=files)
                self.assertEqual(r.status_code, 200)

    def test_unicode_method_name_with_bytesio(self):
        """Scenario 8: Unicode method with BytesIO file-like object."""
        from io import BytesIO
        files = {'file': BytesIO(b'some binary data \xcf\x80')}
        r = requests.request(method=u'POST', url=u'http://httpbin.org/post', files=files)
        self.assertEqual(r.status_code, 200)


if __name__ == '__main__':
    unittest.main()