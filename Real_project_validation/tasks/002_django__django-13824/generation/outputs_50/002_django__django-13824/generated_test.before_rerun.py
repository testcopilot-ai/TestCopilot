from django.http import HttpResponseRedirect, HttpResponsePermanentRedirect
from django.shortcuts import redirect
from django.test import SimpleTestCase


class RedirectPreserveRequestTests(SimpleTestCase):
    def test_temporary_redirect_preserves_request_with_307(self):
        response = redirect("/some/url/", preserve_request=True)
        self.assertIsInstance(response, HttpResponseRedirect)
        self.assertEqual(response.status_code, 307)
        self.assertEqual(response.url, "/some/url/")

    def test_temporary_redirect_without_preserve_request_uses_302(self):
        response = redirect("/some/url/")
        self.assertIsInstance(response, HttpResponseRedirect)
        self.assertEqual(response.status_code, 302)
        self.assertEqual(response.url, "/some/url/")

    def test_permanent_redirect_preserves_request_with_308(self):
        response = redirect("/some/url/", permanent=True, preserve_request=True)
        self.assertIsInstance(response, HttpResponsePermanentRedirect)
        self.assertEqual(response.status_code, 308)
        self.assertEqual(response.url, "/some/url/")

    def test_permanent_redirect_without_preserve_request_uses_301(self):
        response = redirect("/some/url/", permanent=True)
        self.assertIsInstance(response, HttpResponsePermanentRedirect)
        self.assertEqual(response.status_code, 301)
        self.assertEqual(response.url, "/some/url/")

    def test_absolute_url_temporary_redirect_preserves_request(self):
        response = redirect("https://example.com/path/", preserve_request=True)
        self.assertIsInstance(response, HttpResponseRedirect)
        self.assertEqual(response.status_code, 307)
        self.assertEqual(response.url, "https://example.com/path/")

    def test_absolute_url_permanent_redirect_preserves_request(self):
        response = redirect(
            "https://example.com/path/",
            permanent=True,
            preserve_request=True,
        )
        self.assertIsInstance(response, HttpResponsePermanentRedirect)
        self.assertEqual(response.status_code, 308)
        self.assertEqual(response.url, "https://example.com/path/")
