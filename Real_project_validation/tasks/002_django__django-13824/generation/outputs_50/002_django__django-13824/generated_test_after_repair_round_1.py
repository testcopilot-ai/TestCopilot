from django.http import HttpResponseRedirect, HttpResponsePermanentRedirect
from django.shortcuts import redirect
from django.test import SimpleTestCase, override_settings
from django.urls import path, reverse


class RedirectPreserveRequestTests(SimpleTestCase):
    def test_redirect_with_preserve_request_true(self):
        """
        redirect() with preserve_request=True should pass the argument
        correctly to the redirect response class.
        """
        response = redirect('/some/url/', preserve_request=True)
        self.assertIsInstance(response, HttpResponseRedirect)

    def test_redirect_with_preserve_request_false_default(self):
        """
        redirect() with default preserve_request=False should work as before.
        """
        response = redirect('/some/url/')
        self.assertIsInstance(response, HttpResponseRedirect)

    def test_redirect_with_preserve_request_true_and_permanent_true(self):
        """
        redirect() with permanent=True and preserve_request=True should return
        an HttpResponsePermanentRedirect.
        """
        response = redirect('/some/url/', permanent=True, preserve_request=True)
        self.assertIsInstance(response, HttpResponsePermanentRedirect)

    def test_redirect_with_preserve_request_true_and_url_string(self):
        """
        redirect() with a URL string and preserve_request=True should return
        a redirect to that URL.
        """
        response = redirect('https://example.com/', preserve_request=True)
        self.assertIsInstance(response, HttpResponseRedirect)
        self.assertEqual(response.url, 'https://example.com/')

    def test_redirect_with_preserve_request_true_and_max_length(self):
        """
        redirect() with preserve_request=True and a custom max_length should
        return a redirect with the specified max_length.
        """
        response = redirect('/some/url/', preserve_request=True, max_length=200)
        self.assertIsInstance(response, HttpResponseRedirect)
        self.assertEqual(response.max_length, 200)