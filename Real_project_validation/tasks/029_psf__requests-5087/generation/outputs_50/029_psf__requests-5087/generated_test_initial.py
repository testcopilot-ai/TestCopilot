import pytest
import threading
import requests
from requests.exceptions import ChunkedEncodingError, ContentDecodingError, ConnectionError
from tests.testserver.server import Server, consume_socket_content


def test_response_content_retains_chunked_encoding_error():
    """Verify that accessing response.content twice retains a ChunkedEncodingError.

    See https://github.com/kennethreitz/requests/issues/4965
    """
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

    # Access the bad response data again, expect the same error again.
    with pytest.raises(ChunkedEncodingError):
        r.content

    close_server.set()


def test_response_content_retains_content_decoding_error():
    """Verify that accessing response.content twice retains a ContentDecodingError.

    This simulates a decode failure in the stream.
    """
    def response_handler(sock):
        req = consume_socket_content(sock, timeout=0.5)
        # Send a response with invalid content-encoding
        sock.send(
            b'HTTP/1.1 200 OK\r\n'
            b'Content-Encoding: gzip\r\n'
            b'\r\n'
            b'invalid gzip data'
        )

    close_server = threading.Event()
    server = Server(response_handler, wait_to_close_event=close_server)

    with server as (host, port):
        url = 'http://{}:{}/path'.format(host, port)
        r = requests.post(url, stream=True)
        with pytest.raises(ContentDecodingError):
            r.content

    # Access the bad response data again, expect the same error again.
    with pytest.raises(ContentDecodingError):
        r.content

    close_server.set()


def test_response_content_retains_connection_error():
    """Verify that accessing response.content twice retains a ConnectionError.

    This simulates a ReadTimeoutError during streaming.
    """
    def response_handler(sock):
        req = consume_socket_content(sock, timeout=0.5)
        # Send a valid response header but then delay to cause a timeout
        sock.send(
            b'HTTP/1.1 200 OK\r\n'
            b'Transfer-Encoding: chunked\r\n'
            b'\r\n'
        )
        # Don't send any data, causing a read timeout
        import time
        time.sleep(2)

    close_server = threading.Event()
    server = Server(response_handler, wait_to_close_event=close_server)

    with server as (host, port):
        url = 'http://{}:{}/path'.format(host, port)
        r = requests.post(url, stream=True, timeout=0.5)
        with pytest.raises(ConnectionError):
            r.content

    # Access the bad response data again, expect the same error again.
    with pytest.raises(ConnectionError):
        r.content

    close_server.set()


def test_response_content_successful_twice():
    """Verify that accessing response.content twice on a successful response returns the same content."""
    data = b"Hello, World!\n"

    def response_handler(sock):
        req = consume_socket_content(sock, timeout=0.5)
        sock.send(
            b'HTTP/1.1 200 OK\r\n'
            b'Content-Length: {}\r\n'
            b'\r\n'
            b'{}'.format(len(data), data)
        )

    close_server = threading.Event()
    server = Server(response_handler, wait_to_close_event=close_server)

    with server as (host, port):
        url = 'http://{}:{}/path'.format(host, port)
        r = requests.post(url, stream=True)
        content1 = r.content
        content2 = r.content
        assert content1 == data
        assert content2 == data

    close_server.set()


def test_response_content_empty_response():
    """Verify that accessing response.content twice on a 204 No Content returns empty bytes."""
    def response_handler(sock):
        req = consume_socket_content(sock, timeout=0.5)
        sock.send(
            b'HTTP/1.1 204 No Content\r\n'
            b'\r\n'
        )

    close_server = threading.Event()
    server = Server(response_handler, wait_to_close_event=close_server)

    with server as (host, port):
        url = 'http://{}:{}/path'.format(host, port)
        r = requests.post(url, stream=True)
        content1 = r.content
        content2 = r.content
        assert content1 == b''
        assert content2 == b''

    close_server.set()


def test_response_content_after_partial_read_error():
    """Verify that accessing response.content after a partial read that encounters an error re-raises the error."""
    def response_handler(sock):
        req = consume_socket_content(sock, timeout=0.5)
        # Send invalid chunked data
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
        # First, try to read partially via iter_content
        with pytest.raises(ChunkedEncodingError):
            for chunk in r.iter_content(chunk_size=1):
                pass

    # Now access content again, expect the same error
    with pytest.raises(ChunkedEncodingError):
        r.content

    close_server.set()


def test_response_content_non_streamed_error():
    """Verify that accessing response.content twice on a non-streamed response with an error re-raises the error."""
    def response_handler(sock):
        req = consume_socket_content(sock, timeout=0.5)
        # Send invalid chunked data
        sock.send(
            b'HTTP/1.1 200 OK\r\n'
            b'Transfer-Encoding: chunked\r\n'
            b'\r\n2\r\n42\r\n8\r\n123\r\n'  # 5 bytes missing
        )

    close_server = threading.Event()
    server = Server(response_handler, wait_to_close_event=close_server)

    with server as (host, port):
        url = 'http://{}:{}/path'.format(host, port)
        r = requests.post(url, stream=False)  # Non-streamed
        with pytest.raises(ChunkedEncodingError):
            r.content

    # Access the bad response data again, expect the same error again.
    with pytest.raises(ChunkedEncodingError):
        r.content

    close_server.set()