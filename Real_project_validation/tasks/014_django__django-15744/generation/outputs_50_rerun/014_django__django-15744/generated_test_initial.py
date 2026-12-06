import asyncio
from django.test import SimpleTestCase
from django.http import HttpResponse
from django.urls import path, re_path
from django.test import AsyncRequestFactory
from django.test.utils import override_settings
from django.core.asgi import get_asgi_application
from channels.testing import ApplicationCommunicator
from django.views.decorators.csrf import csrf_exempt


@csrf_exempt
def post_echo(request):
    return HttpResponse(request.body)


urlpatterns = [
    path("post/", post_echo),
]


class ASGIPostBodyTest(SimpleTestCase):
    async def _test_post_body(self, body):
        application = get_asgi_application()
        scope = {
            "type": "http",
            "http_version": "1.1",
            "method": "POST",
            "path": "/post/",
            "headers": [],
            "query_string": b"",
            "client": ("127.0.0.1", 12345),
            "server": ("127.0.0.1", 80),
        }
        communicator = ApplicationCommunicator(application, scope)
        await communicator.send_input({"type": "http.request", "body": body})
        response_start = await communicator.receive_output()
        self.assertEqual(response_start["type"], "http.response.start")
        self.assertEqual(response_start["status"], 200)
        response_body = await communicator.receive_output()
        self.assertEqual(response_body["type"], "http.response.body")
        self.assertEqual(response_body["body"], body)

    async def test_post_body_simple(self):
        await self._test_post_body(b"Echo!")

    async def test_post_body_large(self):
        await self._test_post_body(b"x" * 10000)

    async def test_post_body_binary(self):
        await self._test_post_body(b"\x00\x01\x02\xff\xfe")

    async def test_post_body_empty(self):
        await self._test_post_body(b"")

    async def test_post_body_unicode(self):
        await self._test_post_body("Hello 世界".encode("utf-8"))

    async def test_post_body_json(self):
        await self._test_post_body(b'{"key": "value"}')

    async def test_post_body_with_query_string(self):
        application = get_asgi_application()
        scope = {
            "type": "http",
            "http_version": "1.1",
            "method": "POST",
            "path": "/post/",
            "headers": [],
            "query_string": b"foo=bar",
            "client": ("127.0.0.1", 12345),
            "server": ("127.0.0.1", 80),
        }
        communicator = ApplicationCommunicator(application, scope)
        await communicator.send_input({"type": "http.request", "body": b"test"})
        response_start = await communicator.receive_output()
        self.assertEqual(response_start["type"], "http.response.start")
        self.assertEqual(response_start["status"], 200)
        response_body = await communicator.receive_output()
        self.assertEqual(response_body["type"], "http.response.body")
        self.assertEqual(response_body["body"], b"test")