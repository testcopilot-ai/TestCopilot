from django.test import SimpleTestCase
from django.test.utils import override_settings
from django.conf import settings
from django.urls import set_script_prefix, get_script_prefix


class MediaURLStaticURLPrefixTest(SimpleTestCase):
    def setUp(self):
        self.old_script_prefix = get_script_prefix()
        set_script_prefix('/subpath/')

    def tearDown(self):
        set_script_prefix(self.old_script_prefix)

    def test_static_url_http_server_trailing_slash(self):
        with override_settings(STATIC_URL='http://server/'):
            value = settings.STATIC_URL
            self.assertEqual(value, 'http://server/')

    def test_static_url_https_minio_no_tld(self):
        with override_settings(STATIC_URL='https://minio/static/'):
            value = settings.STATIC_URL
            self.assertEqual(value, 'https://minio/static/')

    def test_static_url_http_ip_address(self):
        with override_settings(STATIC_URL='http://192.168.1.1/static/'):
            value = settings.STATIC_URL
            self.assertEqual(value, 'http://192.168.1.1/static/')

    def test_static_url_http_localhost_port(self):
        with override_settings(STATIC_URL='http://localhost:8000/static/'):
            value = settings.STATIC_URL
            self.assertEqual(value, 'http://localhost:8000/static/')

    def test_static_url_absolute_path(self):
        with override_settings(STATIC_URL='/absolute/path/'):
            value = settings.STATIC_URL
            self.assertEqual(value, '/absolute/path/')

    def test_static_url_http_server_no_trailing_slash(self):
        with override_settings(STATIC_URL='http://server'):
            value = settings.STATIC_URL
            self.assertEqual(value, 'http://server')

    def test_static_url_none(self):
        with override_settings(STATIC_URL=None):
            value = settings.STATIC_URL
            self.assertIsNone(value)