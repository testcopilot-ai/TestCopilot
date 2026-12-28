import pytest
from django.test import AsyncRequestFactory, override_settings
from django.urls import path, reverse
from django.http import HttpResponse
from django.views.decorators.csrf import csrf_exempt


@csrf_exempt
def post_echo(request):
    return HttpResponse(request.body)


urlpatterns = [
    path("post/", post_echo, name="post_echo"),
]


@pytest.mark.asyncio
@override_settings(ROOT_URLCONF=__name__)
async def test_post_body_not_closed_prematurely():
    """
    Test that accessing request.body in a view works correctly
    and the body is not closed before the response is generated.
    """
    factory = AsyncRequestFactory()
    request = await factory.post("/post/", data=b"Echo!", content_type="text/plain")
    response = await post_echo(request)
    content = b"".join([chunk async for chunk in response])
    assert content == b"Echo!"