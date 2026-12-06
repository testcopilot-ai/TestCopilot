from django.test import SimpleTestCase
from django.conf import settings
from django.test.utils import override_settings
from django.urls import set_script_prefix, get_script_prefix


class MediaURLStaticURLPrefixTest(SimpleTestCase):
    def setUp(self):
        self.old_script_prefix = get_script_prefix()
        set_script_prefix('/subpath/')

    def tearDown(self):
        set_script_prefix(self.old_script_prefix)

    def test_static_url_http_server_trailing_slash(self):
        """STATIC_URL='http://server/' should not get a '/' prefix."""
        with override_settings(STATIC_URL='http://server/'):
            from django.conf import settings
            # Access the setting to trigger _add_script_prefix
            value = settings.STATIC_URL
            self.assertEqual(value, 'http://server/')

    def test_static_url_https_minio_no_tld(self):
        """STATIC_URL='https://minio/static/' should not get a '/' prefix."""
        with override_settings(STATIC_URL='https://minio/static/'):
            from django.conf import settings
            value = settings.STATIC_URL
            self.assertEqual(value, 'https://minio/static/')

    def test_static_url_http_ip_address(self):
        """STATIC_URL='http://192.168.1.1/static/' should not get a '/' prefix."""
        with override_settings(STATIC_URL='http://192.168.1.1/static/'):
            from django.conf import settings
            value = settings.STATIC_URL
            self.assertEqual(value, 'http://192.168.1.1/static/')

    def test_static_url_http_localhost_port(self):
        """STATIC_URL='http://localhost:8000/static/' should not get a '/' prefix."""
        with override_settings(STATIC_URL='http://localhost:8000/static/'):
            from django.conf import settings
            value = settings.STATIC_URL
            self.assertEqual(value, 'http://localhost:8000/static/')

    def test_static_url_absolute_path(self):
        """STATIC_URL='/absolute/path/' should not get a '/' prefix."""
        with override_settings(STATIC_URL='/absolute/path/'):
            from django.conf import settings
            value = settings.STATIC_URL
            self.assertEqual(value, '/absolute/path/')

    def test_static_url_http_server_no_trailing_slash(self):
        """STATIC_URL='http://server' should not get a '/' prefix."""
        with override_settings(STATIC_URL='http://server'):
            from django.conf import settings
            value = settings.STATIC_URL
            self.assertEqual(value, 'http://server')

    def test_static_url_none(self):
        """STATIC_URL=None should return None unchanged."""
        with override_settings(STATIC_URL=None):
            from django.conf import settings
            value = settings.STATIC_URL
            self.assertIsNone(value)