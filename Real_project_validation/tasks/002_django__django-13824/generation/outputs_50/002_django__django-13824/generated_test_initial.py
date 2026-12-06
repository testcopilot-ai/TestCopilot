from django.http import HttpResponseRedirect, HttpResponsePermanentRedirect
from django.shortcuts import redirect
from django.test import SimpleTestCase, override_settings
from django.urls import path, reverse
from django.test.client import RequestFactory


class RedirectPreserveRequestTests(SimpleTestCase):
    def test_redirect_with_preserve_request_true(self):
        """
        redirect() with preserve_request=True should return a response with
        preserve_request set to True.
        """
        response = redirect('/some/url/', preserve_request=True)
        self.assertIsInstance(response, HttpResponseRedirect)
        self.assertTrue(response.preserve_request)

    def test_redirect_with_preserve_request_false_default(self):
        """
        redirect() with default preserve_request=False should return a response
        with preserve_request set to False.
        """
        response = redirect('/some/url/')
        self.assertIsInstance(response, HttpResponseRedirect)
        self.assertFalse(response.preserve_request)

    def test_redirect_with_preserve_request_true_and_permanent_true(self):
        """
        redirect() with permanent=True and preserve_request=True should return
        an HttpResponsePermanentRedirect with preserve_request=True.
        """
        response = redirect('/some/url/', permanent=True, preserve_request=True)
        self.assertIsInstance(response, HttpResponsePermanentRedirect)
        self.assertTrue(response.preserve_request)

    def test_redirect_with_preserve_request_true_and_model_instance(self):
        """
        redirect() with a model instance and preserve_request=True should
        preserve the preserve_request attribute.
        """
        # We need a minimal model with get_absolute_url
        from django.db import models

        class TestModel(models.Model):
            slug = models.SlugField(unique=True)

            def get_absolute_url(self):
                return f'/test/{self.slug}/'

            class Meta:
                app_label = 'test_redirect'

        obj = TestModel(slug='test-slug')
        response = redirect(obj, preserve_request=True)
        self.assertIsInstance(response, HttpResponseRedirect)
        self.assertEqual(response.url, '/test/test-slug/')
        self.assertTrue(response.preserve_request)

    def test_redirect_with_preserve_request_true_and_view_name(self):
        """
        redirect() with a view name and preserve_request=True should preserve
        the preserve_request attribute.
        """
        # Define a simple view and URL pattern
        def dummy_view(request):
            pass

        urlpatterns = [
            path('test-view/<int:pk>/', dummy_view, name='test-view'),
        ]

        with override_settings(ROOT_URLCONF=__name__):
            # We need to set the urlpatterns for the test module
            import sys
            this_module = sys.modules[__name__]
            this_module.urlpatterns = urlpatterns

            response = redirect('test-view', pk=42, preserve_request=True)
            self.assertIsInstance(response, HttpResponseRedirect)
            self.assertEqual(response.url, '/test-view/42/')
            self.assertTrue(response.preserve_request)

    def test_redirect_with_preserve_request_true_and_url_string(self):
        """
        redirect() with a URL string and preserve_request=True should preserve
        the preserve_request attribute.
        """
        response = redirect('https://example.com/', preserve_request=True)
        self.assertIsInstance(response, HttpResponseRedirect)
        self.assertEqual(response.url, 'https://example.com/')
        self.assertTrue(response.preserve_request)

    def test_redirect_with_preserve_request_true_and_max_length(self):
        """
        redirect() with preserve_request=True and a custom max_length should
        preserve both attributes.
        """
        response = redirect('/some/url/', preserve_request=True, max_length=200)
        self.assertIsInstance(response, HttpResponseRedirect)
        self.assertTrue(response.preserve_request)
        self.assertEqual(response.max_length, 200)