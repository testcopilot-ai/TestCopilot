import pytest
import threading
import requests
from requests.exceptions import ChunkedEncodingError, ContentDecodingError, ConnectionError
from tests.testserver.server import Server, consume_socket_content


def test_response_content_retains_chunked_encoding_error():
    """Verify that accessing response.content a second time after a ChunkedEncodingError
    raises the same exception again, not returning an empty string."""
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

        # Second access should also raise the same exception
        with pytest.raises(ChunkedEncodingError):
            r.content

    close_server.set()


def test_response_content_retains_content_decoding_error():
    """Verify that accessing response.content a second time after a ContentDecodingError
    raises the same exception again, not returning an empty string."""
    def response_handler(sock):
        req = consume_socket_content(sock, timeout=0.5)
        # Send response with corrupted compressed data
        sock.send(
            b'HTTP/1.1 200 OK\r\n'
            b'Content-Encoding: gzip\r\n'
            b'Content-Length: 10\r\n'
            b'\r\n'
            b'\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\x03'  # Invalid gzip data
        )

    close_server = threading.Event()
    server = Server(response_handler, wait_to_close_event=close_server)

    with server as (host, port):
        url = 'http://{}:{}/path'.format(host, port)
        r = requests.get(url, stream=True)
        with pytest.raises(ContentDecodingError):
            r.content

        # Second access should also raise the same exception
        with pytest.raises(ContentDecodingError):
            r.content

    close_server.set()


def test_response_content_retains_read_timeout_error():
    """Verify that accessing response.content a second time after a ReadTimeoutError
    raises the same exception again, not returning an empty string."""
    def response_handler(sock):
        req = consume_socket_content(sock, timeout=0.5)
        # Send headers but never send body data, causing read timeout
        sock.send(
            b'HTTP/1.1 200 OK\r\n'
            b'Content-Length: 100\r\n'
            b'\r\n'
        )
        # Don't send any body data, causing timeout on read

    close_server = threading.Event()
    server = Server(response_handler, wait_to_close_event=close_server)

    with server as (host, port):
        url = 'http://{}:{}/path'.format(host, port)
        r = requests.get(url, stream=True, timeout=0.1)
        with pytest.raises(ConnectionError):
            r.content

        # Second access should also raise the same exception
        with pytest.raises(ConnectionError):
            r.content

    close_server.set()


def test_response_content_multiple_accesses_after_error():
    """Verify that accessing response.content multiple times after an error
    consistently raises the same exception each time."""
    def response_handler(sock):
        req = consume_socket_content(sock, timeout=0.5)
        # Send invalid chunked data
        sock.send(
            b'HTTP/1.1 200 OK\r\n'
            b'Transfer-Encoding: chunked\r\n'
            b'\r\n2\r\n42\r\n8\r\n123\r\n'
        )

    close_server = threading.Event()
    server = Server(response_handler, wait_to_close_event=close_server)

    with server as (host, port):
        url = 'http://{}:{}/path'.format(host, port)
        r = requests.post(url, stream=True)
        with pytest.raises(ChunkedEncodingError):
            r.content

        # Multiple subsequent accesses should all raise the same exception
        for _ in range(3):
            with pytest.raises(ChunkedEncodingError):
                r.content

    close_server.set()


def test_response_content_successful_then_successful():
    """Verify that accessing response.content twice after a successful response
    returns the same content both times (no regression for normal cases)."""
    def response_handler(sock):
        req = consume_socket_content(sock, timeout=0.5)
        sock.send(
            b'HTTP/1.1 200 OK\r\n'
            b'Content-Length: 5\r\n'
            b'\r\n'
            b'Hello'
        )

    close_server = threading.Event()
    server = Server(response_handler, wait_to_close_event=close_server)

    with server as (host, port):
        url = 'http://{}:{}/path'.format(host, port)
        r = requests.get(url, stream=True)
        content1 = r.content
        content2 = r.content
        assert content1 == b'Hello'
        assert content2 == b'Hello'

    close_server.set()


def test_response_text_after_error():
    """Verify that accessing response.text after response.content raised an error
    also raises the same exception."""
    def response_handler(sock):
        req = consume_socket_content(sock, timeout=0.5)
        # Send invalid chunked data
        sock.send(
            b'HTTP/1.1 200 OK\r\n'
            b'Transfer-Encoding: chunked\r\n'
            b'\r\n2\r\n42\r\n8\r\n123\r\n'
        )

    close_server = threading.Event()
    server = Server(response_handler, wait_to_close_event=close_server)

    with server as (host, port):
        url = 'http://{}:{}/path'.format(host, port)
        r = requests.post(url, stream=True)
        with pytest.raises(ChunkedEncodingError):
            r.content

        # Accessing .text should also raise the same exception
        with pytest.raises(ChunkedEncodingError):
            r.text

    close_server.set()


def test_response_iter_content_after_error():
    """Verify that iterating over response.iter_content() after response.content
    raised an error also raises the same exception."""
    def response_handler(sock):
        req = consume_socket_content(sock, timeout=0.5)
        # Send invalid chunked data
        sock.send(
            b'HTTP/1.1 200 OK\r\n'
            b'Transfer-Encoding: chunked\r\n'
            b'\r\n2\r\n42\r\n8\r\n123\r\n'
        )

    close_server = threading.Event()
    server = Server(response_handler, wait_to_close_event=close_server)

    with server as (host, port):
        url = 'http://{}:{}/path'.format(host, port)
        r = requests.post(url, stream=True)
        with pytest.raises(ChunkedEncodingError):
            r.content

        # Iterating should also raise the same exception
        with pytest.raises(ChunkedEncodingError):
            for chunk in r.iter_content():
                pass

    close_server.set()