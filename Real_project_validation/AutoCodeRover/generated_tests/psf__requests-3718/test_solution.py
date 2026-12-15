import pytest
from unittest.mock import Mock, patch
from requests.exceptions import ConnectionError, ChunkedEncodingError, ContentDecodingError
from requests.models import Response
from requests.structures import CaseInsensitiveDict
from io import BytesIO

# Import the actual module from the repository
from bears.general.InvalidLinkBear import InvalidLinkBear


def test_get_status_code_with_none_raw_attribute():
    """Test that get_status_code handles None raw attribute gracefully."""
    link = "http://httpbin.org/status/301"
    timeout = 10
    
    # Mock the response to have raw = None
    mock_response = Mock(spec=Response)
    mock_response.raw = None
    mock_response.status_code = 200
    
    with patch('requests.head', return_value=mock_response):
        result = InvalidLinkBear.get_status_code(link, timeout)
        assert result == 200


def test_get_status_code_with_none_raw_and_content_access():
    """Test that accessing content with None raw doesn't raise AttributeError."""
    link = "http://httpbin.org/status/301"
    timeout = 10
    
    # Create a response that will trigger the content access path
    mock_response = Mock(spec=Response)
    mock_response.raw = None
    mock_response.status_code = 200
    
    # Simulate the exact scenario from the bug report
    with patch('requests.head', return_value=mock_response):
        with patch.object(mock_response, 'content', new_callable=Mock) as mock_content:
            mock_content.side_effect = AttributeError("'NoneType' object has no attribute 'read'")
            try:
                result = InvalidLinkBear.get_status_code(link, timeout)
                assert result == 200
            except AttributeError as e:
                pytest.fail(f"AttributeError raised: {e}")


def test_redirect_threshold_with_mocked_none_raw():
    """Test the redirect threshold scenario that caused the bug."""
    long_url_redirect = [
        "https://bitbucket.org/api/301",
        "https://bitbucket.org/api/302"
    ]
    short_url_redirect = [
        "http://httpbin.org/status/301"
    ]
    
    # Mock the head requests to return responses with raw=None
    mock_response = Mock(spec=Response)
    mock_response.raw = None
    mock_response.status_code = 200
    
    with patch('requests.head', return_value=mock_response):
        bear = InvalidLinkBear()
        try:
            result = list(bear.run("valid", long_url_redirect, follow_redirects='yeah'))
            # Should not raise AttributeError
        except AttributeError as e:
            pytest.fail(f"AttributeError raised: {e}")


def test_get_status_code_with_protocol_error():
    """Test handling of ProtocolError when raw is None."""
    link = "http://httpbin.org/status/301"
    timeout = 10
    
    mock_response = Mock(spec=Response)
    mock_response.raw = None
    
    with patch('requests.head', return_value=mock_response):
        with patch.object(mock_response, 'content', new_callable=Mock) as mock_content:
            mock_content.side_effect = ChunkedEncodingError("ProtocolError")
            try:
                result = InvalidLinkBear.get_status_code(link, timeout)
                # Should handle gracefully
            except ChunkedEncodingError:
                pass  # Expected exception


def test_get_status_code_with_decode_error():
    """Test handling of DecodeError when raw is None."""
    link = "http://httpbin.org/status/301"
    timeout = 10
    
    mock_response = Mock(spec=Response)
    mock_response.raw = None
    
    with patch('requests.head', return_value=mock_response):
        with patch.object(mock_response, 'content', new_callable=Mock) as mock_content:
            mock_content.side_effect = ContentDecodingError("DecodeError")
            try:
                result = InvalidLinkBear.get_status_code(link, timeout)
                # Should handle gracefully
            except ContentDecodingError:
                pass  # Expected exception


def test_get_status_code_with_read_timeout_error():
    """Test handling of ReadTimeoutError when raw is None."""
    link = "http://httpbin.org/status/301"
    timeout = 10
    
    mock_response = Mock(spec=Response)
    mock_response.raw = None
    
    with patch('requests.head', return_value=mock_response):
        with patch.object(mock_response, 'content', new_callable=Mock) as mock_content:
            mock_content.side_effect = ConnectionError("ReadTimeoutError")
            try:
                result = InvalidLinkBear.get_status_code(link, timeout)
                # Should handle gracefully
            except ConnectionError:
                pass  # Expected exception


def test_get_status_code_with_valid_raw():
    """Test that normal operation still works with valid raw attribute."""
    link = "http://httpbin.org/status/301"
    timeout = 10
    
    mock_response = Mock(spec=Response)
    mock_response.raw = BytesIO(b"test content")
    mock_response.status_code = 200
    
    with patch('requests.head', return_value=mock_response):
        result = InvalidLinkBear.get_status_code(link, timeout)
        assert result == 200


def test_find_links_in_file_with_none_raw():
    """Test find_links_in_file when get_status_code returns response with None raw."""
    file_content = ["http://httpbin.org/status/301"]
    timeout = 10
    link_ignore_regex = None
    
    mock_response = Mock(spec=Response)
    mock_response.raw = None
    mock_response.status_code = 200
    
    with patch('requests.head', return_value=mock_response):
        try:
            result = list(InvalidLinkBear.find_links_in_file(file_content, timeout, link_ignore_regex))
            # Should not raise AttributeError
        except AttributeError as e:
            pytest.fail(f"AttributeError raised: {e}")
