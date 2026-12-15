import pytest
from requests.exceptions import ChunkedEncodingError, ContentDecodingError, ConnectionError
from tests.testserver.server import Server, consume_socket_content
import threading


def test_response_content_retains_chunked_encoding_error():
    """Test that accessing response.content twice retains the ChunkedEncodingError."""
    def response_handler(sock):
        req = consume_socket_content(sock, timeout=0.5)
        # Send invalid chunked data (length mismatch)
        sock.send(
            b'HTTP/1.1 200 OK\r\n'
            b'Transfer-Encoding: chunked\r\n'
            b'\r\n2\r\n42\r\n8\r\n123\r\n'  # 5 bytes missing
        )

    close_server = threading.Event()
    server = Server(response_handler, wait_to_close_event=close_server)

    with server as (host, port):
        url = 'http://{}:{}/path'.format(host, port)
        r = requests.post(url, stream=True)
        with pytest.raises(ChunkedEncodingError):
            r.content

    # Second access should also raise the same error
    with pytest.raises(ChunkedEncodingError):
        r.content

    close_server.set()


def test_response_content_retains_content_decoding_error():
    """Test that accessing response.content twice retains the ContentDecodingError."""
    def response_handler(sock):
        req = consume_socket_content(sock, timeout=0.5)
        # Send response with invalid content-encoding
        sock.send(
            b'HTTP/1.1 200 OK\r\n'
            b'Content-Encoding: gzip\r\n'
            b'Content-Length: 10\r\n'
            b'\r\n'
            b'invalidgzip'
        )

    close_server = threading.Event()
    server = Server(response_handler, wait_to_close_event=close_server)

    with server as (host, port):
        url = 'http://{}:{}/path'.format(host, port)
        r = requests.post(url, stream=True)
        with pytest.raises(ContentDecodingError):
            r.content

    # Second access should also raise the same error
    with pytest.raises(ContentDecodingError):
        r.content

    close_server.set()


def test_response_content_retains_connection_error():
    """Test that accessing response.content twice retains the ConnectionError."""
    def response_handler(sock):
        req = consume_socket_content(sock, timeout=0.5)
        # Send partial response then close connection
        sock.send(
            b'HTTP/1.1 200 OK\r\n'
            b'Content-Length: 100\r\n'
            b'\r\n'
            b'partial data'
        )
        sock.close()

    close_server = threading.Event()
    server = Server(response_handler, wait_to_close_event=close_server)

    with server as (host, port):
        url = 'http://{}:{}/path'.format(host, port)
        r = requests.post(url, stream=True)
        with pytest.raises(ConnectionError):
            r.content

    # Second access should also raise the same error
    with pytest.raises(ConnectionError):
        r.content

    close_server.set()


def test_response_content_returns_empty_string_after_successful_read():
    """Test that after successful content read, second access returns empty string (no error)."""
    def response_handler(sock):
        req = consume_socket_content(sock, timeout=0.5)
        sock.send(
            b'HTTP/1.1 200 OK\r\n'
            b'Content-Length: 5\r\n'
            b'\r\n'
            b'hello'
        )

    close_server = threading.Event()
    server = Server(response_handler, wait_to_close_event=close_server)

    with server as (host, port):
        url = 'http://{}:{}/path'.format(host, port)
        r = requests.post(url, stream=True)
        content = r.content
        assert content == b'hello'

    # Second access should return empty bytes (already consumed)
    assert r.content == b''

    close_server.set()