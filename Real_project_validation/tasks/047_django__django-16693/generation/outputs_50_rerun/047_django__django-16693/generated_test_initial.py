from django.template import Template, RequestContext
from django.template.context import RenderContext
from django.http import HttpRequest
from django.test import RequestFactory, SimpleTestCase, override_settings


def context_processor_returning_none(request):
    return None


def context_processor_returning_string(request):
    return "hello"


def context_processor_returning_int(request):
    return 42


def context_processor_returning_list(request):
    return ["a", "b"]


def context_processor_returning_valid_dict(request):
    return {"key": "value"}


def context_processor_returning_empty_dict(request):
    return {}


def context_processor_returning_dict_with_int_keys(request):
    return {1: "value"}


class RequestContextErrorTests(SimpleTestCase):
    request_factory = RequestFactory()

    @override_settings(
        TEMPLATES=[
            {
                "BACKEND": "django.template.backends.django.DjangoTemplates",
                "OPTIONS": {
                    "context_processors": [
                        "django.template.context_processors.request",
                        "template_tests.test_context.context_processor_returning_none",
                    ],
                },
            }
        ],
    )
    def test_context_processor_returning_none(self):
        request_context = RequestContext(HttpRequest())
        msg = (
            "Context processor context_processor_returning_none didn't return a "
            "dictionary."
        )
        with self.assertRaisesMessage(TypeError, msg):
            with request_context.bind_template(Template("")):
                pass

    @override_settings(
        TEMPLATES=[
            {
                "BACKEND": "django.template.backends.django.DjangoTemplates",
                "OPTIONS": {
                    "context_processors": [
                        "django.template.context_processors.request",
                        "template_tests.test_context.context_processor_returning_string",
                    ],
                },
            }
        ],
    )
    def test_context_processor_returning_string(self):
        request_context = RequestContext(HttpRequest())
        msg = (
            "Context processor context_processor_returning_string didn't return a "
            "dictionary."
        )
        with self.assertRaisesMessage(TypeError, msg):
            with request_context.bind_template(Template("")):
                pass

    @override_settings(
        TEMPLATES=[
            {
                "BACKEND": "django.template.backends.django.DjangoTemplates",
                "OPTIONS": {
                    "context_processors": [
                        "django.template.context_processors.request",
                        "template_tests.test_context.context_processor_returning_int",
                    ],
                },
            }
        ],
    )
    def test_context_processor_returning_int(self):
        request_context = RequestContext(HttpRequest())
        msg = (
            "Context processor context_processor_returning_int didn't return a "
            "dictionary."
        )
        with self.assertRaisesMessage(TypeError, msg):
            with request_context.bind_template(Template("")):
                pass

    @override_settings(
        TEMPLATES=[
            {
                "BACKEND": "django.template.backends.django.DjangoTemplates",
                "OPTIONS": {
                    "context_processors": [
                        "django.template.context_processors.request",
                        "template_tests.test_context.context_processor_returning_list",
                    ],
                },
            }
        ],
    )
    def test_context_processor_returning_list(self):
        request_context = RequestContext(HttpRequest())
        msg = (
            "Context processor context_processor_returning_list didn't return a "
            "dictionary."
        )
        with self.assertRaisesMessage(TypeError, msg):
            with request_context.bind_template(Template("")):
                pass

    @override_settings(
        TEMPLATES=[
            {
                "BACKEND": "django.template.backends.django.DjangoTemplates",
                "OPTIONS": {
                    "context_processors": [
                        "django.template.context_processors.request",
                        "template_tests.test_context.context_processor_returning_none",
                        "template_tests.test_context.context_processor_returning_valid_dict",
                    ],
                },
            }
        ],
    )
    def test_multiple_processors_one_returning_none(self):
        request_context = RequestContext(HttpRequest())
        msg = (
            "Context processor context_processor_returning_none didn't return a "
            "dictionary."
        )
        with self.assertRaisesMessage(TypeError, msg):
            with request_context.bind_template(Template("")):
                pass

    @override_settings(
        TEMPLATES=[
            {
                "BACKEND": "django.template.backends.django.DjangoTemplates",
                "OPTIONS": {
                    "context_processors": [
                        "django.template.context_processors.request",
                        "template_tests.test_context.context_processor_returning_empty_dict",
                    ],
                },
            }
        ],
    )
    def test_context_processor_returning_empty_dict(self):
        request_context = RequestContext(HttpRequest())
        try:
            with request_context.bind_template(Template("")):
                pass
        except TypeError:
            self.fail("Context processor returning empty dict raised TypeError unexpectedly")

    @override_settings(
        TEMPLATES=[
            {
                "BACKEND": "django.template.backends.django.DjangoTemplates",
                "OPTIONS": {
                    "context_processors": [
                        "django.template.context_processors.request",
                        "template_tests.test_context.context_processor_returning_dict_with_int_keys",
                    ],
                },
            }
        ],
    )
    def test_context_processor_returning_dict_with_int_keys(self):
        request_context = RequestContext(HttpRequest())
        try:
            with request_context.bind_template(Template("")):
                pass
        except TypeError:
            self.fail("Context processor returning dict with int keys raised TypeError unexpectedly")