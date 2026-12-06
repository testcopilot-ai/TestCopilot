

---

STRICT RERUN REQUIREMENTS:

1. Generate only standalone Python regression tests.
2. Do not import imaginary modules such as task_app, app, main, solution, or tools.* unless they visibly exist in the repository.
3. Do not invent application factories, endpoints, Celery apps, or helper modules.
4. Do not write files into source directories, call git, call subprocess, or modify production code.
5. Test only public observable behavior: return values, exceptions, warnings, rendered output, status code, parsed result, object state, or public API behavior.
6. Do not assert private implementation details unless the issue explicitly requires it.
7. The test must be specific enough to fail on the buggy checkout and pass on the fixed checkout.
8. Prefer minimal focused tests over broad scenario collections.
9. Keep imports minimal and valid for the checked-out repository.
10. If unsure, use only public APIs shown in the repository source or issue.


---

TEST REPAIR INSTRUCTIONS:

The previous generated test was invalid. Repair it.

Validation rule:
A repaired test is accepted only if the SAME test:
1. FAILS on the buggy checkout.
2. PASSES on the fixed checkout after applying the official patch.

Important rules:
1. Generate only a standalone Python regression test file.
2. Do not import imaginary modules such as task_app, app, main, solution, or tools.* unless they visibly exist in the repository.
3. Do not invent Flask apps, Celery apps, endpoints, files, helper modules, or fixtures.
4. Do not call subprocess, git, shell commands, network, apply_patch, or modify production code.
5. Do not test private implementation details unless the issue explicitly requires it.
6. Use public observable behavior only: returned value, raised exception, warning, parsed output, HTTP status code, public object state, rendered output, or public API behavior.
7. Do not create a weak test that passes on both buggy and fixed versions.
8. Prefer one focused regression test over many broad tests.
9. If the previous test failed on the fixed version, correct the assertion or imports.
10. The output must be only valid Python test code.

BEGIN_PREVIOUS_GENERATED_TEST
import asyncio
from django.test import SimpleTestCase
from django.http import HttpResponse
from django.urls import path, re_path
from django.test import AsyncRequestFactory
from django.test.utils import override_settings
from django.core.asgi import get_asgi_application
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
END_PREVIOUS_GENERATED_TEST

BEGIN_FIXED_VERSION_FAILURE_OUTPUT
==================================================
ERROR: test_post_body_empty (testcopilot_generated.test_generated.ASGIPostBodyTest)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "[LOCAL_PATH_OMITTED]", line 325, in __call__
    return call_result.result()
  File "[LOCAL_PATH_OMITTED]", line 451, in result
    return self.__get_result()
  File "[LOCAL_PATH_OMITTED]", line 403, in __get_result
    raise self._exception
  File "[LOCAL_PATH_OMITTED]", line 365, in main_wrap
    result = await awaitable
  File "[LOCAL_PATH_OMITTED]", line 53, in test_post_body_empty
    await self._test_post_body(b"")
  File "[LOCAL_PATH_OMITTED]", line 34, in _test_post_body
    communicator = ApplicationCommunicator(application, scope)
NameError: name 'ApplicationCommunicator' is not defined

======================================================================
ERROR: test_post_body_json (testcopilot_generated.test_generated.ASGIPostBodyTest)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "[LOCAL_PATH_OMITTED]", line 325, in __call__
    return call_result.result()
  File "[LOCAL_PATH_OMITTED]", line 451, in result
    return self.__get_result()
  File "[LOCAL_PATH_OMITTED]", line 403, in __get_result
    raise self._exception
  File "[LOCAL_PATH_OMITTED]", line 365, in main_wrap
    result = await awaitable
  File "[LOCAL_PATH_OMITTED]", line 59, in test_post_body_json
    await self._test_post_body(b'{"key": "value"}')
  File "[LOCAL_PATH_OMITTED]", line 34, in _test_post_body
    communicator = ApplicationCommunicator(application, scope)
NameError: name 'ApplicationCommunicator' is not defined

======================================================================
ERROR: test_post_body_large (testcopilot_generated.test_generated.ASGIPostBodyTest)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "[LOCAL_PATH_OMITTED]", line 325, in __call__
    return call_result.result()
  File "[LOCAL_PATH_OMITTED]", line 451, in result
    return self.__get_result()
  File "[LOCAL_PATH_OMITTED]", line 403, in __get_result
    raise self._exception
  File "[LOCAL_PATH_OMITTED]", line 365, in main_wrap
    result = await awaitable
  File "[LOCAL_PATH_OMITTED]", line 47, in test_post_body_large
    await self._test_post_body(b"x" * 10000)
  File "[LOCAL_PATH_OMITTED]", line 34, in _test_post_body
    communicator = ApplicationCommunicator(application, scope)
NameError: name 'ApplicationCommunicator' is not defined

======================================================================
ERROR: test_post_body_simple (testcopilot_generated.test_generated.ASGIPostBodyTest)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "[LOCAL_PATH_OMITTED]", line 325, in __call__
    return call_result.result()
  File "[LOCAL_PATH_OMITTED]", line 451, in result
    return self.__get_result()
  File "[LOCAL_PATH_OMITTED]", line 403, in __get_result
    raise self._exception
  File "[LOCAL_PATH_OMITTED]", line 365, in main_wrap
    result = await awaitable
  File "[LOCAL_PATH_OMITTED]", line 44, in test_post_body_simple
    await self._test_post_body(b"Echo!")
  File "[LOCAL_PATH_OMITTED]", line 34, in _test_post_body
    communicator = ApplicationCommunicator(application, scope)
NameError: name 'ApplicationCommunicator' is not defined

======================================================================
ERROR: test_post_body_unicode (testcopilot_generated.test_generated.ASGIPostBodyTest)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "[LOCAL_PATH_OMITTED]", line 325, in __call__
    return call_result.result()
  File "[LOCAL_PATH_OMITTED]", line 451, in result
    return self.__get_result()
  File "[LOCAL_PATH_OMITTED]", line 403, in __get_result
    raise self._exception
  File "[LOCAL_PATH_OMITTED]", line 365, in main_wrap
    result = await awaitable
  File "[LOCAL_PATH_OMITTED]", line 56, in test_post_body_unicode
    await self._test_post_body("Hello 世界".encode("utf-8"))
  File "[LOCAL_PATH_OMITTED]", line 34, in _test_post_body
    communicator = ApplicationCommunicator(application, scope)
NameError: name 'ApplicationCommunicator' is not defined

======================================================================
ERROR: test_post_body_with_query_string (testcopilot_generated.test_generated.ASGIPostBodyTest)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "[LOCAL_PATH_OMITTED]", line 325, in __call__
    return call_result.result()
  File "[LOCAL_PATH_OMITTED]", line 451, in result
    return self.__get_result()
  File "[LOCAL_PATH_OMITTED]", line 403, in __get_result
    raise self._exception
  File "[LOCAL_PATH_OMITTED]", line 365, in main_wrap
    result = await awaitable
  File "[LOCAL_PATH_OMITTED]", line 73, in test_post_body_with_query_string
    communicator = ApplicationCommunicator(application, scope)
NameError: name 'ApplicationCommunicator' is not defined

----------------------------------------------------------------------
Ran 7 tests in 0.019s

FAILED (errors=7)

END_FIXED_VERSION_FAILURE_OUTPUT

BEGIN_BUGGY_VERSION_OUTPUT
ackages/asgiref/sync.py", line 325, in __call__
    return call_result.result()
  File "[LOCAL_PATH_OMITTED]", line 451, in result
    return self.__get_result()
  File "[LOCAL_PATH_OMITTED]", line 403, in __get_result
    raise self._exception
  File "[LOCAL_PATH_OMITTED]", line 365, in main_wrap
    result = await awaitable
  File "[LOCAL_PATH_OMITTED]", line 47, in test_post_body_large
    await self._test_post_body(b"x" * 10000)
  File "[LOCAL_PATH_OMITTED]", line 34, in _test_post_body
    communicator = ApplicationCommunicator(application, scope)
NameError: name 'ApplicationCommunicator' is not defined

======================================================================
ERROR: test_post_body_simple (testcopilot_generated.test_generated.ASGIPostBodyTest)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "[LOCAL_PATH_OMITTED]", line 325, in __call__
    return call_result.result()
  File "[LOCAL_PATH_OMITTED]", line 451, in result
    return self.__get_result()
  File "[LOCAL_PATH_OMITTED]", line 403, in __get_result
    raise self._exception
  File "[LOCAL_PATH_OMITTED]", line 365, in main_wrap
    result = await awaitable
  File "[LOCAL_PATH_OMITTED]", line 44, in test_post_body_simple
    await self._test_post_body(b"Echo!")
  File "[LOCAL_PATH_OMITTED]", line 34, in _test_post_body
    communicator = ApplicationCommunicator(application, scope)
NameError: name 'ApplicationCommunicator' is not defined

======================================================================
ERROR: test_post_body_unicode (testcopilot_generated.test_generated.ASGIPostBodyTest)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "[LOCAL_PATH_OMITTED]", line 325, in __call__
    return call_result.result()
  File "[LOCAL_PATH_OMITTED]", line 451, in result
    return self.__get_result()
  File "[LOCAL_PATH_OMITTED]", line 403, in __get_result
    raise self._exception
  File "[LOCAL_PATH_OMITTED]", line 365, in main_wrap
    result = await awaitable
  File "[LOCAL_PATH_OMITTED]", line 56, in test_post_body_unicode
    await self._test_post_body("Hello 世界".encode("utf-8"))
  File "[LOCAL_PATH_OMITTED]", line 34, in _test_post_body
    communicator = ApplicationCommunicator(application, scope)
NameError: name 'ApplicationCommunicator' is not defined

======================================================================
ERROR: test_post_body_with_query_string (testcopilot_generated.test_generated.ASGIPostBodyTest)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "[LOCAL_PATH_OMITTED]", line 325, in __call__
    return call_result.result()
  File "[LOCAL_PATH_OMITTED]", line 451, in result
    return self.__get_result()
  File "[LOCAL_PATH_OMITTED]", line 403, in __get_result
    raise self._exception
  File "[LOCAL_PATH_OMITTED]", line 365, in main_wrap
    result = await awaitable
  File "[LOCAL_PATH_OMITTED]", line 73, in test_post_body_with_query_string
    communicator = ApplicationCommunicator(application, scope)
NameError: name 'ApplicationCommunicator' is not defined

----------------------------------------------------------------------
Ran 7 tests in 0.021s

FAILED (errors=7)

END_BUGGY_VERSION_OUTPUT

