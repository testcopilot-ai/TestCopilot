import pytest
import requests
from requests.compat import builtin_str

def test_unicode_method_name_does_not_cause_error():
    """
    Test that using a unicode method name (e.g., u'POST') does not cause
    a UnicodeDecodeError when sending a request with files.
    """
    # Use a simple file-like object to simulate file upload
    files = {'file': ('test.txt', b'some content')}
    # Use unicode method name to trigger the bug
    response = requests.request(method=u'POST', url='http://httpbin.org/post', files=files)
    assert response.status_code == 200

def test_unicode_method_name_upper_conversion():
    """
    Test that the method is properly converted to a byte string (not unicode)
    after upper() call, preventing unicode infection of headers.
    """
    # Simulate the internal conversion that should happen
    method = u'post'
    converted = builtin_str(method).upper()
    assert isinstance(converted, str)
    assert converted == 'POST'

def test_unicode_method_name_without_files():
    """
    Test that unicode method name works even without file uploads.
    """
    response = requests.request(method=u'GET', url='http://httpbin.org/get')
    assert response.status_code == 200

def test_unicode_method_name_lowercase():
    """
    Test that lowercase unicode method name is properly uppercased.
    """
    response = requests.request(method=u'get', url='http://httpbin.org/get')
    assert response.status_code == 200

def test_unicode_method_name_with_data():
    """
    Test that unicode method name works with data parameter.
    """
    response = requests.request(method=u'POST', url='http://httpbin.org/post', data={'key': 'value'})
    assert response.status_code == 200