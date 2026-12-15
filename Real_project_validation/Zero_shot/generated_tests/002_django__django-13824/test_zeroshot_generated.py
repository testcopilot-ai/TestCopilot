import pytest
from django.conf import settings
from django.test.utils import override_settings
from django.urls import set_script_prefix, clear_script_prefix


@pytest.fixture(autouse=True)
def reset_script_prefix():
    clear_script_prefix()
    yield
    clear_script_prefix()


class TestStaticUrlWithHttpPrefix:
    """Test that STATIC_URL with http:// prefix is not modified."""

    @override_settings(STATIC_URL="http://minio/static/")
    def test_static_url_http_prefix_not_prefixed(self):
        """STATIC_URL starting with http:// should not get SCRIPT_NAME prefix."""
        set_script_prefix("/subpath/")
        from django.conf import settings
        # The bug: settings.STATIC_URL becomes "/http://minio/static/"
        # Expected: settings.STATIC_URL stays "http://minio/static/"
        assert settings.STATIC_URL == "http://minio/static/", (
            f"STATIC_URL should remain 'http://minio/static/' but got '{settings.STATIC_URL}'"
        )

    @override_settings(STATIC_URL="https://cdn.example.com/static/")
    def test_static_url_https_prefix_not_prefixed(self):
        """STATIC_URL starting with https:// should not get SCRIPT_NAME prefix."""
        set_script_prefix("/app/")
        from django.conf import settings
        assert settings.STATIC_URL == "https://cdn.example.com/static/", (
            f"STATIC_URL should remain 'https://cdn.example.com/static/' but got '{settings.STATIC_URL}'"
        )

    @override_settings(STATIC_URL="http://localhost:8000/static/")
    def test_static_url_http_with_port_not_prefixed(self):
        """STATIC_URL with http:// and port should not get SCRIPT_NAME prefix."""
        set_script_prefix("/mysite/")
        from django.conf import settings
        assert settings.STATIC_URL == "http://localhost:8000/static/", (
            f"STATIC_URL should remain 'http://localhost:8000/static/' but got '{settings.STATIC_URL}'"
        )

    @override_settings(STATIC_URL="http://server/")
    def test_static_url_http_server_not_prefixed(self):
        """STATIC_URL with http://server/ should not get SCRIPT_NAME prefix."""
        set_script_prefix("/sub/")
        from django.conf import settings
        assert settings.STATIC_URL == "http://server/", (
            f"STATIC_URL should remain 'http://server/' but got '{settings.STATIC_URL}'"
        )


class TestMediaUrlWithHttpPrefix:
    """Test that MEDIA_URL with http:// prefix is not modified."""

    @override_settings(MEDIA_URL="http://minio/media/")
    def test_media_url_http_prefix_not_prefixed(self):
        """MEDIA_URL starting with http:// should not get SCRIPT_NAME prefix."""
        set_script_prefix("/subpath/")
        from django.conf import settings
        assert settings.MEDIA_URL == "http://minio/media/", (
            f"MEDIA_URL should remain 'http://minio/media/' but got '{settings.MEDIA_URL}'"
        )

    @override_settings(MEDIA_URL="https://cdn.example.com/media/")
    def test_media_url_https_prefix_not_prefixed(self):
        """MEDIA_URL starting with https:// should not get SCRIPT_NAME prefix."""
        set_script_prefix("/app/")
        from django.conf import settings
        assert settings.MEDIA_URL == "https://cdn.example.com/media/", (
            f"MEDIA_URL should remain 'https://cdn.example.com/media/' but got '{settings.MEDIA_URL}'"
        )


class TestAbsolutePathPrefixing:
    """Test that absolute paths still get SCRIPT_NAME prefix."""

    @override_settings(STATIC_URL="/static/")
    def test_absolute_path_gets_prefixed(self):
        """Absolute path STATIC_URL should get SCRIPT_NAME prefix."""
        set_script_prefix("/subpath/")
        from django.conf import settings
        assert settings.STATIC_URL == "/subpath/static/", (
            f"STATIC_URL should be '/subpath/static/' but got '{settings.STATIC_URL}'"
        )

    @override_settings(MEDIA_URL="/media/")
    def test_absolute_media_path_gets_prefixed(self):
        """Absolute path MEDIA_URL should get SCRIPT_NAME prefix."""
        set_script_prefix("/app/")
        from django.conf import settings
        assert settings.MEDIA_URL == "/app/media/", (
            f"MEDIA_URL should be '/app/media/' but got '{settings.MEDIA_URL}'"
        )


class TestNoneValue:
    """Test that None values are handled correctly."""

    @override_settings(STATIC_URL=None)
    def test_static_url_none(self):
        """STATIC_URL=None should remain None."""
        set_script_prefix("/subpath/")
        from django.conf import settings
        assert settings.STATIC_URL is None

    @override_settings(MEDIA_URL=None)
    def test_media_url_none(self):
        """MEDIA_URL=None should remain None."""
        set_script_prefix("/subpath/")
        from django.conf import settings
        assert settings.MEDIA_URL is None