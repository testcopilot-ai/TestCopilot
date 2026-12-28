import pytest
from django.http import HttpRequest
from django.template import Template, RequestContext
from django.test import override_settings


def context_processor_returning_none(request):
    return None


def context_processor_returning_string(request):
    return "not a dict"


@override_settings(
    TEMPLATES=[
        {
            "BACKEND": "django.template.backends.django.DjangoTemplates",
            "OPTIONS": {
                "context_processors": [
                    "django.template.context_processors.request",
                    "test_context_processors.context_processor_returning_none",
                ],
            },
        }
    ],
)
def test_context_processor_returns_none():
    request = HttpRequest()
    request_context = RequestContext(request)
    with pytest.raises(TypeError, match="didn't return a dictionary"):
        with request_context.bind_template(Template("")):
            pass


@override_settings(
    TEMPLATES=[
        {
            "BACKEND": "django.template.backends.django.DjangoTemplates",
            "OPTIONS": {
                "context_processors": [
                    "django.template.context_processors.request",
                    "test_context_processors.context_processor_returning_string",
                ],
            },
        }
    ],
)
def test_context_processor_returns_string():
    request = HttpRequest()
    request_context = RequestContext(request)
    with pytest.raises(TypeError, match="didn't return a dictionary"):
        with request_context.bind_template(Template("")):
            pass