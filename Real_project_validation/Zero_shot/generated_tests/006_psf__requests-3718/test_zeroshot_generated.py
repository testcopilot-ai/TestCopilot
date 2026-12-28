import pytest
from requests import Response


def test_response_content_none_when_raw_is_none():
    """Test that accessing content on a Response with raw=None returns None instead of raising AttributeError."""
    r = Response()
    r.status_code = 200
    r.raw = None
    # This should not raise AttributeError: 'NoneType' object has no attribute 'read'
    assert r.content is None


def test_response_content_none_when_status_code_zero():
    """Test that accessing content on a Response with status_code=0 returns None."""
    r = Response()
    r.status_code = 0
    r.raw = None
    assert r.content is None


def test_response_content_none_when_raw_is_none_and_status_code_zero():
    """Test that accessing content on a Response with both raw=None and status_code=0 returns None."""
    r = Response()
    r.status_code = 0
    r.raw = None
    assert r.content is None


def test_response_content_raises_attribute_error_without_fix():
    """Test that the buggy behavior would raise AttributeError when raw is None and status_code != 0."""
    r = Response()
    r.status_code = 200
    r.raw = None
    # This should not raise; if it does, the fix is not applied
    try:
        result = r.content
        assert result is None
    except AttributeError as e:
        pytest.fail(f"AttributeError raised: {e}")


def test_response_content_works_with_valid_raw():
    """Test that content still works correctly when raw is a valid file-like object."""
    import io
    r = Response()
    r.status_code = 200
    r.raw = io.BytesIO(b"test content")
    assert r.content == b"test content"