from django.test import SimpleTestCase, override_settings
from django.conf import settings


class MediaURLStaticURLPrefixTest(SimpleTestCase):
    def test_static_url_http_with_trailing_slash_no_path(self):
        """STATIC_URL='http://server/' should not get a '/' prefix."""
        with override_settings(STATIC_URL='http://server/'):
            self.assertEqual(settings.STATIC_URL, 'http://server/')

    def test_static_url_http_with_path(self):
        """STATIC_URL='http://minio/static/' should not get a '/' prefix."""
        with override_settings(STATIC_URL='http://minio/static/'):
            self.assertEqual(settings.STATIC_URL, 'http://minio/static/')

    def test_static_url_https_with_path(self):
        """STATIC_URL='https://cdn.example.com/assets/' should not get a '/' prefix."""
        with override_settings(STATIC_URL='https://cdn.example.com/assets/'):
            self.assertEqual(settings.STATIC_URL, 'https://cdn.example.com/assets/')

    def test_static_url_http_with_port(self):
        """STATIC_URL='http://localhost:8000/static/' should not get a '/' prefix."""
        with override_settings(STATIC_URL='http://localhost:8000/static/'):
            self.assertEqual(settings.STATIC_URL, 'http://localhost:8000/static/')

    def test_static_url_absolute_path(self):
        """STATIC_URL='/absolute/path/' should not get a '/' prefix."""
        with override_settings(STATIC_URL='/absolute/path/'):
            self.assertEqual(settings.STATIC_URL, '/absolute/path/')

    def test_static_url_none(self):
        """STATIC_URL=None should remain None."""
        with override_settings(STATIC_URL=None):
            self.assertIsNone(settings.STATIC_URL)

    def test_static_url_http_without_trailing_slash(self):
        """STATIC_URL='http://server' should not get a '/' prefix."""
        with override_settings(STATIC_URL='http://server'):
            self.assertEqual(settings.STATIC_URL, 'http://server')