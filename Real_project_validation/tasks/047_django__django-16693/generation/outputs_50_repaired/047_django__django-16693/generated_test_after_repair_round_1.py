from django.template import Template, RequestContext
from django.http import HttpRequest
from django.test import SimpleTestCase, override_settings


def context_processor_returns_none(request):
    return None


def context_processor_returns_int(request):
    return 42


def context_processor_returns_list(request):
    return [1, 2, 3]


def context_processor_returns_string(request):
    return "not a dict"


def context_processor_returns_dict(request):
    return {"key": "value"}


class ContextProcessorErrorTests(SimpleTestCase):
    @override_settings(
        TEMPLATES=[{
            "BACKEND": "django.template.backends.django.DjangoTemplates",
            "OPTIONS": {
                "context_processors": [
                    "testcopilot_generated.test_generated.context_processor_returns_none",
                ],
            },
        }]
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
        TEMPLATES=[{
            "BACKEND": "django.template.backends.django.DjangoTemplates",
            "OPTIONS": {
                "context_processors": [
                    "testcopilot_generated.test_generated.context_processor_returns_int",
                ],
            },
        }]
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
        TEMPLATES=[{
            "BACKEND": "django.template.backends.django.DjangoTemplates",
            "OPTIONS": {
                "context_processors": [
                    "testcopilot_generated.test_generated.context_processor_returns_list",
                ],
            },
        }]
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
        TEMPLATES=[{
            "BACKEND": "django.template.backends.django.DjangoTemplates",
            "OPTIONS": {
                "context_processors": [
                    "testcopilot_generated.test_generated.context_processor_returns_string",
                ],
            },
        }]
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
        TEMPLATES=[{
            "BACKEND": "django.template.backends.django.DjangoTemplates",
            "OPTIONS": {
                "context_processors": [
                    "testcopilot_generated.test_generated.context_processor_returns_dict",
                ],
            },
        }]
    )
    def test_context_processor_returns_dict(self):
        request_context = RequestContext(HttpRequest())
        try:
            with request_context.bind_template(Template("")):
                pass
        except TypeError:
            self.fail("Context processor returning a dict raised TypeError unexpectedly.")

    @override_settings(
        TEMPLATES=[{
            "BACKEND": "django.template.backends.django.DjangoTemplates",
            "OPTIONS": {
                "context_processors": [
                    "django.template.context_processors.request",
                    "testcopilot_generated.test_generated.context_processor_returns_none",
                ],
            },
        }]
    )
    def test_multiple_processors_one_returns_none(self):
        request_context = RequestContext(HttpRequest())
        msg = (
            "Context processor context_processor_returns_none didn't return a "
            "dictionary."
        )
        with self.assertRaisesMessage(TypeError, msg):
            with request_context.bind_template(Template("")):
                pass