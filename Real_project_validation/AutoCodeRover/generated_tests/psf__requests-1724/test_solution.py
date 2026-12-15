import pytest
import requests
import tempfile
import os

# Helper to create a temporary binary file for testing
@pytest.fixture
def temp_binary_file():
    """Create a temporary binary file with non-ASCII content."""
    content = b'\xcf\x80\xcf\x81\xcf\x82'  # Greek letters pi, rho, sigma
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.bin')
    tmp.write(content)
    tmp.close()
    yield tmp.name
    os.unlink(tmp.name)

class TestUnicodeMethodNames:
    """Test that unicode method names don't cause UnicodeDecodeError."""

    def test_unicode_method_with_binary_file(self, temp_binary_file):
        """Test that using u'POST' with binary file doesn't raise UnicodeDecodeError."""
        files = {u'file': open(temp_binary_file, u'rb')}
        try:
            response = requests.request(method=u'POST', url=u'http://httpbin.org/post', files=files)
        except UnicodeDecodeError:
            pytest.fail("UnicodeDecodeError raised with unicode method name")
        finally:
            files[u'file'].close()

    def test_unicode_method_upper_returns_string(self):
        """Test that method.upper() on unicode method returns a string (not unicode)."""
        method = u'post'
        result = method.upper()
        assert isinstance(result, str), "method.upper() should return str, not unicode"

    def test_unicode_method_with_multiple_files(self, temp_binary_file):
        """Test multiple binary files with unicode method name."""
        files = {
            u'file1': open(temp_binary_file, u'rb'),
            u'file2': open(temp_binary_file, u'rb')
        }
        try:
            response = requests.request(method=u'POST', url=u'http://httpbin.org/post', files=files)
        except UnicodeDecodeError:
            pytest.fail("UnicodeDecodeError raised with unicode method name and multiple files")
        finally:
            for f in files.values():
                f.close()

    def test_unicode_method_with_put(self, temp_binary_file):
        """Test that u'PUT' with binary file doesn't raise UnicodeDecodeError."""
        files = {u'file': open(temp_binary_file, u'rb')}
        try:
            response = requests.request(method=u'PUT', url=u'http://httpbin.org/put', files=files)
        except UnicodeDecodeError:
            pytest.fail("UnicodeDecodeError raised with unicode PUT method")
        finally:
            files[u'file'].close()

    def test_unicode_method_with_patch(self, temp_binary_file):
        """Test that u'PATCH' with binary file doesn't raise UnicodeDecodeError."""
        files = {u'file': open(temp_binary_file, u'rb')}
        try:
            response = requests.request(method=u'PATCH', url=u'http://httpbin.org/patch', files=files)
        except UnicodeDecodeError:
            pytest.fail("UnicodeDecodeError raised with unicode PATCH method")
        finally:
            files[u'file'].close()

    def test_unicode_method_with_delete(self, temp_binary_file):
        """Test that u'DELETE' with binary file doesn't raise UnicodeDecodeError."""
        files = {u'file': open(temp_binary_file, u'rb')}
        try:
            response = requests.request(method=u'DELETE', url=u'http://httpbin.org/delete', files=files)
        except UnicodeDecodeError:
            pytest.fail("UnicodeDecodeError raised with unicode DELETE method")
        finally:
            files[u'file'].close()

    def test_unicode_method_with_get(self, temp_binary_file):
        """Test that u'GET' with binary file doesn't raise UnicodeDecodeError."""
        files = {u'file': open(temp_binary_file, u'rb')}
        try:
            response = requests.request(method=u'GET', url=u'http://httpbin.org/get', files=files)
        except UnicodeDecodeError:
            pytest.fail("UnicodeDecodeError raised with unicode GET method")
        finally:
            files[u'file'].close()

    def test_unicode_method_with_options(self, temp_binary_file):
        """Test that u'OPTIONS' with binary file doesn't raise UnicodeDecodeError."""
        files = {u'file': open(temp_binary_file, u'rb')}
        try:
            response = requests.request(method=u'OPTIONS', url=u'http://httpbin.org/options', files=files)
        except UnicodeDecodeError:
            pytest.fail("UnicodeDecodeError raised with unicode OPTIONS method")
        finally:
            files[u'file'].close()

    def test_unicode_method_with_head(self, temp_binary_file):
        """Test that u'HEAD' with binary file doesn't raise UnicodeDecodeError."""
        files = {u'file': open(temp_binary_file, u'rb')}
        try:
            response = requests.request(method=u'HEAD', url=u'http://httpbin.org/head', files=files)
        except UnicodeDecodeError:
            pytest.fail("UnicodeDecodeError raised with unicode HEAD method")
        finally:
            files[u'file'].close()

    def test_unicode_method_with_large_binary_file(self):
        """Test with a larger binary file containing various non-ASCII bytes."""
        content = bytes(range(128, 256))  # All non-ASCII bytes
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.bin')
        tmp.write(content)
        tmp.close()
        try:
            files = {u'file': open(tmp.name, u'rb')}
            try:
                response = requests.request(method=u'POST', url=u'http://httpbin.org/post', files=files)
            except UnicodeDecodeError:
                pytest.fail("UnicodeDecodeError raised with large binary file and unicode method")
            finally:
                files[u'file'].close()
        finally:
            os.unlink(tmp.name)

    def test_unicode_method_with_empty_binary_file(self):
        """Test with an empty binary file."""
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.bin')
        tmp.close()
        try:
            files = {u'file': open(tmp.name, u'rb')}
            try:
                response = requests.request(method=u'POST', url=u'http://httpbin.org/post', files=files)
            except UnicodeDecodeError:
                pytest.fail("UnicodeDecodeError raised with empty binary file and unicode method")
            finally:
                files[u'file'].close()
        finally:
            os.unlink(tmp.name)
