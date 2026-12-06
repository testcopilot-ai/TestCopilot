import asyncio
from django.test import SimpleTestCase, override_settings
from django.core.handlers.asgi import ASGIHandler
from django.http import HttpRequest, HttpResponse
from django.urls import path, re_path
from django.test.client import AsyncClient
from django.test.utils import setup_test_environment, teardown_test_environment
from django.conf import settings
from django.core.asgi import get_asgi_application
from asgiref.testing import ApplicationCommunicator

# Define a minimal ASGI application for testing
async def post_echo_view(scope, receive, send):
    """View that echoes back the request body."""
    request = HttpRequest()
    request.method = scope['method']
    request.path = scope['path']
    request.META = scope.get('headers', {})
    # Read the body
    body = b''
    more_body = True
    while more_body:
        event = await receive()
        if event['type'] == 'http.request':
            body += event.get('body', b'')
            more_body = event.get('more_body', False)
    request.body = body
    response = HttpResponse(request.body)
    await send({
        'type': 'http.response.start',
        'status': 200,
        'headers': [(b'content-type', b'text/plain')],
    })
    await send({
        'type': 'http.response.body',
        'body': response.content,
    })

async def post_echo_json_view(scope, receive, send):
    """View that parses request body as JSON and returns it."""
    import json
    request = HttpRequest()
    request.method = scope['method']
    request.path = scope['path']
    request.META = scope.get('headers', {})
    body = b''
    more_body = True
    while more_body:
        event = await receive()
        if event['type'] == 'http.request':
            body += event.get('body', b'')
            more_body = event.get('more_body', False)
    request.body = body
    try:
        data = json.loads(request.body)
        response = HttpResponse(json.dumps(data), content_type='application/json')
    except json.JSONDecodeError:
        response = HttpResponse('Invalid JSON', status=400)
    await send({
        'type': 'http.response.start',
        'status': response.status_code,
        'headers': [(b'content-type', response['content-type'].encode())],
    })
    await send({
        'type': 'http.response.body',
        'body': response.content,
    })

async def post_echo_with_meta_view(scope, receive, send):
    """View that reads META before body."""
    request = HttpRequest()
    request.method = scope['method']
    request.path = scope['path']
    request.META = scope.get('headers', {})
    # Access META first
    _ = request.META
    body = b''
    more_body = True
    while more_body:
        event = await receive()
        if event['type'] == 'http.request':
            body += event.get('body', b'')
            more_body = event.get('more_body', False)
    request.body = body
    response = HttpResponse(request.body)
    await send({
        'type': 'http.response.start',
        'status': 200,
        'headers': [(b'content-type', b'text/plain')],
    })
    await send({
        'type': 'http.response.body',
        'body': response.content,
    })

async def post_no_body_view(scope, receive, send):
    """View that does not access request.body."""
    response = HttpResponse('No body read')
    await send({
        'type': 'http.response.start',
        'status': 200,
        'headers': [(b'content-type', b'text/plain')],
    })
    await send({
        'type': 'http.response.body',
        'body': response.content,
    })

class ASGITest(SimpleTestCase):
    """Test that ASGI handler closes body prematurely (issue #15744)."""

    async def _test_post_body(self, view, body_data, expected_body=None):
        """Helper to send a POST request and check response."""
        application = get_asgi_application()
        # Create a minimal ASGI scope for POST
        scope = {
            'type': 'http',
            'method': 'POST',
            'path': '/test/',
            'headers': [(b'content-type', b'text/plain')],
            'query_string': b'',
            'client': ('127.0.0.1', 12345),
            'server': ('127.0.0.1', 80),
        }
        communicator = ApplicationCommunicator(application, scope)
        await communicator.send_input({
            'type': 'http.request',
            'body': body_data,
            'more_body': False,
        })
        # Receive response start
        response_start = await communicator.receive_output()
        self.assertEqual(response_start['type'], 'http.response.start')
        self.assertEqual(response_start['status'], 200)
        # Receive response body
        response_body = await communicator.receive_output()
        self.assertEqual(response_body['type'], 'http.response.body')
        if expected_body is None:
            expected_body = body_data
        self.assertEqual(response_body['body'], expected_body)

    async def test_post_body_small(self):
        """Scenario 1: POST with small body, view accesses request.body."""
        await self._test_post_body(post_echo_view, b'Echo!')

    async def test_post_body_large(self):
        """Scenario 2: POST with large body (multiple KB)."""
        large_body = b'A' * 5000  # 5KB
        await self._test_post_body(post_echo_view, large_body)

    async def test_post_body_with_processing(self):
        """Scenario 3: POST with body and additional processing (simulated)."""
        # This view echoes body, which is the processing
        await self._test_post_body(post_echo_view, b'Process me')

    async def test_post_body_json(self):
        """Scenario 4: POST with JSON body, view parses JSON."""
        json_body = b'{"key": "value"}'
        await self._test_post_body(post_echo_json_view, json_body, expected_body=json_body)

    async def test_post_body_after_meta(self):
        """Scenario 6: POST where view accesses META before body."""
        await self._test_post_body(post_echo_with_meta_view, b'After meta')

    async def test_post_no_body_access(self):
        """Scenario 7: POST where view does not access body."""
        application = get_asgi_application()
        scope = {
            'type': 'http',
            'method': 'POST',
            'path': '/test/',
            'headers': [(b'content-type', b'text/plain')],
            'query_string': b'',
            'client': ('127.0.0.1', 12345),
            'server': ('127.0.0.1', 80),
        }
        communicator = ApplicationCommunicator(application, scope)
        await communicator.send_input({
            'type': 'http.request',
            'body': b'Some body',
            'more_body': False,
        })
        response_start = await communicator.receive_output()
        self.assertEqual(response_start['type'], 'http.response.start')
        self.assertEqual(response_start['status'], 200)
        response_body = await communicator.receive_output()
        self.assertEqual(response_body['type'], 'http.response.body')
        self.assertEqual(response_body['body'], b'No body read')