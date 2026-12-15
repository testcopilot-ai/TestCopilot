import pytest
from flask import Flask, redirect

def test_redirect_uses_app_redirect_method():
    """Test that flask.redirect uses the app's redirect method when in app context."""
    app = Flask(__name__)
    
    # Override the app's redirect method to return a custom response
    class CustomResponse:
        def __init__(self, location, code):
            self.location = location
            self.status_code = code
    
    original_redirect = app.redirect
    app.redirect = lambda location, code=302: CustomResponse(location, code)
    
    with app.app_context():
        response = redirect("/custom-path", 301)
        assert response.location == "/custom-path"
        assert response.status_code == 301

def test_redirect_without_app_context():
    """Test that flask.redirect works without app context using werkzeug's redirect."""
    response = redirect("https://example.com", 302)
    assert response.location == "https://example.com"
    assert response.status_code == 302

def test_redirect_uses_app_response_class():
    """Test that the app's redirect method uses the app's response_class."""
    app = Flask(__name__)
    
    # Create a custom response class
    class CustomResponse:
        def __init__(self, response, status, headers):
            self.response = response
            self.status_code = status
            self.headers = headers
    
    app.response_class = CustomResponse
    
    with app.app_context():
        response = redirect("/test", 302)
        assert isinstance(response, CustomResponse)
        assert response.status_code == 302

def test_redirect_custom_status_code():
    """Test that redirect works with custom status codes."""
    app = Flask(__name__)
    
    with app.app_context():
        response = redirect("/test", 307)
        assert response.status_code == 307
        assert response.location == "/test"

def test_redirect_override_behavior():
    """Test that overriding app.redirect changes behavior of flask.redirect."""
    app = Flask(__name__)
    
    # Override to raise an exception
    def custom_redirect(location, code=302):
        raise RuntimeError("Custom redirect called")
    
    app.redirect = custom_redirect
    
    with app.app_context():
        with pytest.raises(RuntimeError, match="Custom redirect called"):
            redirect("/test")

def test_redirect_works_without_app():
    """Test that redirect works when no app context is available."""
    response = redirect("https://example.com/path", 301)
    assert response.status_code == 301
    assert response.location == "https://example.com/path"