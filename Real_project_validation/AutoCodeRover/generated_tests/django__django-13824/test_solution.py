import pytest
from django.conf import settings
from django.core.exceptions import ImproperlyConfigured
from django.test import override_settings, TestCase
from django.templatetags.static import static
from django.contrib.staticfiles.storage import staticfiles_storage
from django.urls import get_script_prefix


class TestStaticUrlHandling(TestCase):
    
    @override_settings(STATIC_URL="http://minio/static/")
    def test_static_url_with_absolute_url_does_not_get_prefixed_slash(self):
        """STATIC_URL starting with http:// should not get a '/' prefix"""
        result = static("images/app-icons/favicon.ico")
        assert result == "http://minio/static/images/app-icons/favicon.ico", \
            f"Expected 'http://minio/static/images/app-icons/favicon.ico', got '{result}'"
        assert not result.startswith("//"), f"URL should not start with double slash: {result}"

    @override_settings(STATIC_URL="http://server/")
    def test_static_url_with_trailing_slash_does_not_get_extra_prefix(self):
        """STATIC_URL ending with / should not get an extra '/' prefix"""
        result = static("test.css")
        assert result == "http://server/test.css", \
            f"Expected 'http://server/test.css', got '{result}'"

    @override_settings(STATIC_URL="https://cdn.example.com/assets/")
    def test_static_url_with_https_absolute_url(self):
        """HTTPS absolute URLs should work correctly"""
        result = static("js/main.js")
        assert result == "https://cdn.example.com/assets/js/main.js", \
            f"Expected 'https://cdn.example.com/assets/js/main.js', got '{result}'"

    @override_settings(STATIC_URL="http://minio/static/", FORCE_SCRIPT_NAME="/app")
    def test_static_url_with_absolute_url_and_script_name(self):
        """SCRIPT_NAME should not be prepended to absolute STATIC_URL"""
        result = static("images/logo.png")
        assert result == "http://minio/static/images/logo.png", \
            f"Expected 'http://minio/static/images/logo.png', got '{result}'"
        assert not result.startswith("/app"), \
            f"SCRIPT_NAME should not be prepended: {result}"

    @override_settings(STATIC_URL="http://minio/static/")
    def test_staticfiles_storage_url_with_absolute_url(self):
        """staticfiles_storage.url should handle absolute URLs correctly"""
        result = staticfiles_storage.url("css/style.css")
        assert result == "http://minio/static/css/style.css", \
            f"Expected 'http://minio/static/css/style.css', got '{result}'"

    @override_settings(STATIC_URL="http://minio/static/")
    def test_static_url_does_not_add_leading_slash_to_absolute_url(self):
        """The leading '/' should not be added to absolute STATIC_URL"""
        from django.contrib.staticfiles.storage import StaticFilesStorage
        storage = StaticFilesStorage()
        result = storage.url("js/app.js")
        assert result == "http://minio/static/js/app.js", \
            f"Expected 'http://minio/static/js/app.js', got '{result}'"
        assert not result.startswith("/http"), \
            f"URL should not start with '/http': {result}"

    @override_settings(STATIC_URL="http://minio/static/")
    def test_static_url_with_subdirectory(self):
        """Nested paths should work correctly with absolute STATIC_URL"""
        result = static("images/subdir/icon.png")
        assert result == "http://minio/static/images/subdir/icon.png", \
            f"Expected 'http://minio/static/images/subdir/icon.png', got '{result}'"

    @override_settings(STATIC_URL="http://minio/static/")
    def test_static_url_with_query_string(self):
        """Query strings should be preserved"""
        result = static("file.js?v=2")
        assert result == "http://minio/static/file.js?v=2", \
            f"Expected 'http://minio/static/file.js?v=2', got '{result}'"

    @override_settings(STATIC_URL="http://minio/static/")
    def test_static_url_with_fragment(self):
        """URL fragments should be preserved"""
        result = static("file.html#section")
        assert result == "http://minio/static/file.html#section", \
            f"Expected 'http://minio/static/file.html#section', got '{result}'"

    @override_settings(STATIC_URL="http://minio/static/")
    def test_static_url_does_not_break_with_empty_path(self):
        """Empty path should return the STATIC_URL itself"""
        result = static("")
        assert result == "http://minio/static/", \
            f"Expected 'http://minio/static/', got '{result}'"
