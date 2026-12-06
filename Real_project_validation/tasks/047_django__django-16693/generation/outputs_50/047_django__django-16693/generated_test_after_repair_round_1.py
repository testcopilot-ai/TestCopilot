from django.http import HttpRequest
from django.template import Template
from django.template.context import RequestContext
from django.test import SimpleTestCase, override_settings


def context_processor_returns_none(request):
    return None


def context_processor_returns_list(request):
    return ["a", "b"]


def context_processor_returns_int(request):
    return 42


def context_processor_returns_string(request):
    return "hello"


def context_processor_returns_dict(request):
    return {"key": "value"}


def context_processor_returns_empty_dict(request):
    return {}


class ContextProcessorErrorTests(SimpleTestCase):
    @override_settings(
        TEMPLATES=[
            {
                "BACKEND": "django.template.backends.django.DjangoTemplates",
                "OPTIONS": {
                    "context_processors": [
                        "django.template.context_processors.request",
                        "template_tests.test_context.context_processor_returns_none",
                    ],
                },
            }
        ],
    )
    def test_context_processor_returns_none(self):
        request_context = RequestContext(HttpRequest())
        msg = (
            "Context processor context_processor_returns_none didn't return a "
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
                        "template_tests.test_context.context_processor_returns_list",
                    ],
                },
            }
        ],
    )
    def test_context_processor_returns_list(self):
        request_context = RequestContext(HttpRequest())
        msg = (
            "Context processor context_processor_returns_list didn't return a "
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
                        "template_tests.test_context.context_processor_returns_int",
                    ],
                },
            }
        ],
    )
    def test_context_processor_returns_int(self):
        request_context = RequestContext(HttpRequest())
        msg = (
            "Context processor context_processor_returns_int didn't return a "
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
                        "template_tests.test_context.context_processor_returns_string",
                    ],
                },
            }
        ],
    )
    def test_context_processor_returns_string(self):
        request_context = RequestContext(HttpRequest())
        msg = (
            "Context processor context_processor_returns_string didn't return a "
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
                        "template_tests.test_context.context_processor_returns_none",
                        "template_tests.test_context.context_processor_returns_dict",
                    ],
                },
            }
        ],
    )
    def test_multiple_processors_one_returns_wrong_type(self):
        request_context = RequestContext(HttpRequest())
        msg = (
            "Context processor context_processor_returns_none didn't return a "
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
                        "template_tests.test_context.context_processor_returns_dict",
                    ],
                },
            }
        ],
    )
    def test_context_processor_returns_valid_dict(self):
        request_context = RequestContext(HttpRequest())
        with request_context.bind_template(Template("")):
            pass
        self.assertEqual(request_context["key"], "value")

    @override_settings(
        TEMPLATES=[
            {
                "BACKEND": "django.template.backends.django.DjangoTemplates",
                "OPTIONS": {
                    "context_processors": [
                        "django.template.context_processors.request",
                        "template_tests.test_context.context_processor_returns_empty_dict",
                    ],
                },
            }
        ],
    )
    def test_context_processor_returns_empty_dict(self):
        request_context = RequestContext(HttpRequest())
        with request_context.bind_template(Template("")):
            pass
        self.assertNotIn("key", request_context)