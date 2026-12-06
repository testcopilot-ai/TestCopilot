import unittest
import requests
from requests.sessions import Session
from requests.compat import builtin_str

class TestUnicodeMethodName(unittest.TestCase):
    def test_unicode_method_with_binary_file(self):
        """Test that a Unicode method string (u'POST') with a binary file upload does not raise UnicodeDecodeError."""
        files = {'file': ('test.txt', b'\xcf\x80\xcf\x81\xcf\x89\xcf\x84\xce\xbf\xce\xbd')}
        r = requests.request(method=u'POST', url='http://httpbin.org/post', files=files)
        self.assertEqual(r.status_code, 200)

    def test_unicode_method_without_files(self):
        """Test that a Unicode method string (u'GET') without file uploads works correctly."""
        r = requests.request(method=u'GET', url='http://httpbin.org/get')
        self.assertEqual(r.status_code, 200)

    def test_byte_string_method_with_binary_file(self):
        """Test that a byte-string method (b'POST') with a binary file upload works correctly."""
        files = {'file': ('test.txt', b'\xcf\x80\xcf\x81\xcf\x89\xcf\x84\xce\xbf\xce\xbd')}
        r = requests.request(method=b'POST', url='http://httpbin.org/post', files=files)
        self.assertEqual(r.status_code, 200)

    def test_unicode_method_with_ascii_file(self):
        """Test that a Unicode method string (u'POST') with an ASCII-only file upload works correctly."""
        files = {'file': ('test.txt', b'hello world')}
        r = requests.request(method=u'POST', url='http://httpbin.org/post', files=files)
        self.assertEqual(r.status_code, 200)

    def test_unicode_method_with_non_ascii_headers(self):
        """Test that a Unicode method string (u'POST') with non-ASCII header values does not raise UnicodeDecodeError."""
        headers = {'X-Custom': 'value\xc3\xa9'}
        r = requests.request(method=u'POST', url='http://httpbin.org/post', headers=headers)
        self.assertEqual(r.status_code, 200)

    def test_unicode_put_method_with_binary_file(self):
        """Test that a Unicode method string (u'PUT') with a binary file upload works correctly."""
        files = {'file': ('test.txt', b'\xcf\x80\xcf\x81\xcf\x89\xcf\x84\xce\xbf\xce\xbd')}
        r = requests.request(method=u'PUT', url='http://httpbin.org/put', files=files)
        self.assertEqual(r.status_code, 200)

    def test_unicode_method_with_text_mode_file(self):
        """Test that a Unicode method string (u'POST') with a text-mode file does not raise UnicodeDecodeError."""
        import io
        file_content = 'some text content'
        files = {'file': ('test.txt', io.StringIO(file_content))}
        r = requests.request(method=u'POST', url='http://httpbin.org/post', files=files)
        self.assertEqual(r.status_code, 200)

    def test_unicode_method_via_session(self):
        """Test that a Unicode method string (u'POST') with a binary file upload via Session.request() works correctly."""
        session = Session()
        files = {'file': ('test.txt', b'\xcf\x80\xcf\x81\xcf\x89\xcf\x84\xce\xbf\xce\xbd')}
        r = session.request(method=u'POST', url='http://httpbin.org/post', files=files)
        self.assertEqual(r.status_code, 200)

if __name__ == '__main__':
    unittest.main()