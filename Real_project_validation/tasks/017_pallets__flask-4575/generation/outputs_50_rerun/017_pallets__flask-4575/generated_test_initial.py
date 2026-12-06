import pytest
from flask import Flask, redirect

def test_redirect_no_app():
    """Calling flask.redirect without an active application context should fall back to werkzeug.utils.redirect."""
    response = redirect("https://localhost", 307)
    assert response.location == "https://localhost"
    assert response.status_code == 307

def test_redirect_with_app_override():
    """Calling flask.redirect within an active application context where the app's redirect method is overridden should call the overridden method."""
    app = Flask(__name__)
    def custom_redirect(location, code=302):
        raise ValueError("Custom redirect called")
    app.redirect = custom_redirect
    with app.app_context():
        with pytest.raises(ValueError, match="Custom redirect called"):
            redirect("other")

def test_redirect_with_app_default():
    """Calling flask.redirect within an active application context without overriding should use the app's default redirect method."""
    app = Flask(__name__)
    with app.app_context():
        response = redirect("/other")
        assert response.location == "/other"
        assert response.status_code == 302

def test_redirect_no_app_custom_code():
    """Calling flask.redirect without an app context with a custom status code should use that code."""
    response = redirect("https://example.com", 301)
    assert response.location == "https://example.com"
    assert response.status_code == 301

def test_redirect_with_app_custom_code():
    """Calling flask.redirect within an app context with a custom status code should use that code."""
    app = Flask(__name__)
    with app.app_context():
        response = redirect("/path", 303)
        assert response.location == "/path"
        assert response.status_code == 303

def test_redirect_with_app_relative_url():
    """Calling flask.redirect with a relative URL within an app context should work."""
    app = Flask(__name__)
    with app.app_context():
        response = redirect("/relative")
        assert response.location == "/relative"
        assert response.status_code == 302

def test_redirect_no_app_no_response_class():
    """Calling flask.redirect without an app context and without passing a Response class should succeed."""
    response = redirect("http://localhost")
    assert response.location == "http://localhost"
    assert response.status_code == 302