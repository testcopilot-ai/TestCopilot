import pytest
from django.conf import settings
from django.templatetags.static import static
from django.test import override_settings


def test_static_url_with_http_scheme_not_prefixed_with_slash():
    with override_settings(STATIC_URL="http://minio/static/"):
        result = static("images/app-icons/favicon.ico")
        assert result == "http://minio/static/images/app-icons/favicon.ico"


def test_static_url_with_https_scheme_not_prefixed_with_slash():
    with override_settings(STATIC_URL="https://cdn.example.com/static/"):
        result = static("css/style.css")
        assert result == "https://cdn.example.com/static/css/style.css"


def test_static_url_with_protocol_relative_not_prefixed_with_slash():
    with override_settings(STATIC_URL="//cdn.example.com/static/"):
        result = static("js/app.js")
        assert result == "//cdn.example.com/static/js/app.js"


def test_static_url_with_http_scheme_and_script_name_set():
    with override_settings(
        STATIC_URL="http://minio/static/",
        FORCE_SCRIPT_NAME="/myapp",
    ):
        result = static("images/logo.png")
        assert result == "http://minio/static/images/logo.png"


def test_static_url_with_http_scheme_no_trailing_slash():
    with override_settings(STATIC_URL="http://minio/static"):
        result = static("images/logo.png")
        assert result == "http://minio/static/images/logo.png"


def test_static_url_relative_path_still_gets_script_name_prefix():
    with override_settings(
        STATIC_URL="/static/",
        FORCE_SCRIPT_NAME="/myapp",
    ):
        result = static("images/logo.png")
        assert result == "/myapp/static/images/logo.png"


def test_static_url_absolute_path_without_scheme_not_double_prefixed():
    with override_settings(STATIC_URL="/static/"):
        result = static("images/logo.png")
        assert result == "/static/images/logo.png"


def test_static_url_http_scheme_does_not_start_with_slash():
    with override_settings(STATIC_URL="http://minio/static/"):
        result = static("images/app-icons/favicon.ico")
        assert not result.startswith("/http://")
        assert result.startswith("http://")


def test_static_url_https_scheme_does_not_start_with_slash():
    with override_settings(STATIC_URL="https://cdn.example.com/static/"):
        result = static("css/style.css")
        assert not result.startswith("/https://")
        assert result.startswith("https://")


def test_static_url_with_port_in_http_scheme():
    with override_settings(STATIC_URL="http://localhost:9000/static/"):
        result = static("images/logo.png")
        assert result == "http://localhost:9000/static/images/logo.png"


def test_static_url_with_script_name_and_http_scheme_no_double_slash():
    with override_settings(
        STATIC_URL="http://minio/static/",
        FORCE_SCRIPT_NAME="/prefix",
    ):
        result = static("images/logo.png")
        assert "//minio" not in result
        assert result == "http://minio/static/images/logo.png"
