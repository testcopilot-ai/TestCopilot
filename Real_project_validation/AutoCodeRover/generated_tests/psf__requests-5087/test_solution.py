import pytest
import requests
from requests.exceptions import ConnectionError, ChunkedEncodingError
from tests.testserver.server import Server, consume_socket_content


def test_response_content_retains_error_on_second_access():
    """Test that accessing response.content a second time after an error
    still raises the same exception instead of returning an empty string."""
    response = requests.post("http://connreset.biz/get/incomplete/chunked", stream=True)
    try:
        response.content
    except Exception:
        pass
    with pytest.raises(Exception):
        response.content


def test_response_content_raises_on_first_access_with_chunked_error():
    """Test that accessing response.content raises an exception on first access
    when the server sends incomplete chunked data."""
    response = requests.post("http://connreset.biz/get/incomplete/chunked", stream=True)
    with pytest.raises((ConnectionError, ChunkedEncodingError)):
        response.content


def test_response_content_raises_same_exception_on_second_access():
    """Test that the exception raised on second access is the same type as
    the first access exception."""
    response = requests.post("http://connreset.biz/get/incomplete/chunked", stream=True)
    try:
        response.content
    except Exception as e:
        first_exception = e
    with pytest.raises(type(first_exception)):
        response.content


def test_response_content_does_not_return_empty_string_after_error():
    """Test that after an error on first access, response.content does not
    return an empty string on second access."""
    response = requests.post("http://connreset.biz/get/incomplete/chunked", stream=True)
    try:
        response.content
    except Exception:
        pass
    content = response.content
    assert content != '', "Expected error on second access, got empty string"


def test_response_content_raises_on_second_access_with_connection_error():
    """Test that a connection error on first access is also raised on second
    access to response.content."""
    response = requests.post("http://connreset.biz/get/incomplete/chunked", stream=True)
    try:
        response.content
    except ConnectionError:
        pass
    with pytest.raises(ConnectionError):
        response.content


def test_response_content_raises_on_second_access_with_chunked_encoding_error():
    """Test that a chunked encoding error on first access is also raised on
    second access to response.content."""
    response = requests.post("http://connreset.biz/get/incomplete/chunked", stream=True)
    try:
        response.content
    except ChunkedEncodingError:
        pass
    with pytest.raises(ChunkedEncodingError):
        response.content


def test_response_content_raises_on_second_access_with_generic_exception():
    """Test that any exception on first access is also raised on second access
    to response.content."""
    response = requests.post("http://connreset.biz/get/incomplete/chunked", stream=True)
    try:
        response.content
    except Exception:
        pass
    with pytest.raises(Exception):
        response.content
