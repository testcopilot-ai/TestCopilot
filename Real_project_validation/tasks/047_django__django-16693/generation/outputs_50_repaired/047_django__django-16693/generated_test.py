from django.template import Template, RequestContext
from django.http import HttpRequest
from django.test import SimpleTestCase, override_settings


def context_processor_returns_none(request):
    return None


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