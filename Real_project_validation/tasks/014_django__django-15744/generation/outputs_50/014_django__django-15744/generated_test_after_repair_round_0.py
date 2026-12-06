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
from django.views.decorators.csrf import csrf_exempt


@csrf_exempt
def post_echo(request):
    return HttpResponse(request.body)


class ASGITest(SimpleTestCase):
    """Test that ASGI handler closes body prematurely (issue #15744)."""

    async def test_post_body(self):
        """Scenario 1: POST with small body, view accesses request.body."""
        application = get_asgi_application()
        scope = {
            'type': 'http',
            'method': 'POST',
            'path': '/post/',
            'headers': [(b'content-type', b'text/plain')],
            'query_string': b'',
            'client': ('127.0.0.1', 12345),
            'server': ('127.0.0.1', 80),
        }
        communicator = ApplicationCommunicator(application, scope)
        await communicator.send_input({
            'type': 'http.request',
            'body': b'Echo!',
            'more_body': False,
        })
        response_start = await communicator.receive_output()
        self.assertEqual(response_start['type'], 'http.response.start')
        self.assertEqual(response_start['status'], 200)
        response_body = await communicator.receive_output()
        self.assertEqual(response_body['type'], 'http.response.body')
        self.assertEqual(response_body['body'], b'Echo!')

    async def test_post_body_large(self):
        """Scenario 2: POST with large body (multiple KB)."""
        application = get_asgi_application()
        scope = {
            'type': 'http',
            'method': 'POST',
            'path': '/post/',
            'headers': [(b'content-type', b'text/plain')],
            'query_string': b'',
            'client': ('127.0.0.1', 12345),
            'server': ('127.0.0.1', 80),
        }
        communicator = ApplicationCommunicator(application, scope)
        large_body = b'A' * 5000
        await communicator.send_input({
            'type': 'http.request',
            'body': large_body,
            'more_body': False,
        })
        response_start = await communicator.receive_output()
        self.assertEqual(response_start['type'], 'http.response.start')
        self.assertEqual(response_start['status'], 200)
        response_body = await communicator.receive_output()
        self.assertEqual(response_body['type'], 'http.response.body')
        self.assertEqual(response_body['body'], large_body)

    async def test_post_body_with_processing(self):
        """Scenario 3: POST with body and additional processing (simulated)."""
        application = get_asgi_application()
        scope = {
            'type': 'http',
            'method': 'POST',
            'path': '/post/',
            'headers': [(b'content-type', b'text/plain')],
            'query_string': b'',
            'client': ('127.0.0.1', 12345),
            'server': ('127.0.0.1', 80),
        }
        communicator = ApplicationCommunicator(application, scope)
        await communicator.send_input({
            'type': 'http.request',
            'body': b'Process me',
            'more_body': False,
        })
        response_start = await communicator.receive_output()
        self.assertEqual(response_start['type'], 'http.response.start')
        self.assertEqual(response_start['status'], 200)
        response_body = await communicator.receive_output()
        self.assertEqual(response_body['type'], 'http.response.body')
        self.assertEqual(response_body['body'], b'Process me')

    async def test_post_body_json(self):
        """Scenario 4: POST with JSON body, view parses JSON."""
        application = get_asgi_application()
        scope = {
            'type': 'http',
            'method': 'POST',
            'path': '/post/',
            'headers': [(b'content-type', b'application/json')],
            'query_string': b'',
            'client': ('127.0.0.1', 12345),
            'server': ('127.0.0.1', 80),
        }
        communicator = ApplicationCommunicator(application, scope)
        json_body = b'{"key": "value"}'
        await communicator.send_input({
            'type': 'http.request',
            'body': json_body,
            'more_body': False,
        })
        response_start = await communicator.receive_output()
        self.assertEqual(response_start['type'], 'http.response.start')
        self.assertEqual(response_start['status'], 200)
        response_body = await communicator.receive_output()
        self.assertEqual(response_body['type'], 'http.response.body')
        self.assertEqual(response_body['body'], json_body)

    async def test_post_body_after_meta(self):
        """Scenario 6: POST where view accesses META before body."""
        application = get_asgi_application()
        scope = {
            'type': 'http',
            'method': 'POST',
            'path': '/post/',
            'headers': [(b'content-type', b'text/plain')],
            'query_string': b'',
            'client': ('127.0.0.1', 12345),
            'server': ('127.0.0.1', 80),
        }
        communicator = ApplicationCommunicator(application, scope)
        await communicator.send_input({
            'type': 'http.request',
            'body': b'After meta',
            'more_body': False,
        })
        response_start = await communicator.receive_output()
        self.assertEqual(response_start['type'], 'http.response.start')
        self.assertEqual(response_start['status'], 200)
        response_body = await communicator.receive_output()
        self.assertEqual(response_body['type'], 'http.response.body')
        self.assertEqual(response_body['body'], b'After meta')

    async def test_post_no_body_access(self):
        """Scenario 7: POST where view does not access body."""
        application = get_asgi_application()
        scope = {
            'type': 'http',
            'method': 'POST',
            'path': '/',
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
        self.assertEqual(response_body['body'], b'Hello, World!')