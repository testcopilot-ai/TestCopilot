import pytest
from django.http import HttpResponse


def test_httpresponse_memoryview_content():
    """HttpResponse should return bytes content when given a memoryview."""
    data = b"Hello, world!"
    response = HttpResponse(memoryview(data))
    assert response.content == data


def test_httpresponse_memoryview_content_type():
    """HttpResponse with memoryview should preserve content type."""
    data = b"test content"
    response = HttpResponse(memoryview(data), content_type="text/plain")
    assert response["Content-Type"] == "text/plain"
    assert response.content == data


def test_httpresponse_memoryview_slice():
    """HttpResponse should handle a sliced memoryview."""
    data = b"Hello, world!"
    mv = memoryview(data)[7:]
    response = HttpResponse(mv)
    assert response.content == b"world!"


def test_httpresponse_memoryview_empty():
    """HttpResponse should handle an empty memoryview."""
    response = HttpResponse(memoryview(b""))
    assert response.content == b""


def test_httpresponse_memoryview_bytes_type():
    """HttpResponse.content should be bytes when initialized with memoryview."""
    data = b"some bytes"
    response = HttpResponse(memoryview(data))
    assert isinstance(response.content, bytes)
    assert response.content == data