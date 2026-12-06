import pytest
from flask import Flask, redirect
from werkzeug.wrappers import Response as BaseResponse

class TestRedirect:
    def test_redirect_no_app(self):
        """Scenario 1: Calling flask.redirect without an active application context"""
        response = redirect("https://localhost", 307)
        assert response.location == "https://localhost"
        assert response.status_code == 307

    def test_redirect_with_app_default(self):
        """Scenario 2: Calling flask.redirect with an active application context and default redirect behavior"""
        app = Flask(__name__)
        with app.app_context():
            response = redirect("https://example.com")
            assert response.location == "https://example.com"
            assert response.status_code == 302

    def test_redirect_with_app_override(self):
        """Scenario 3: Overriding the redirect method on the Flask app object"""
        app = Flask(__name__)
        def custom_redirect(location, code=302):
            raise ValueError("Custom redirect called")
        
        app.redirect = custom_redirect
        
        with app.app_context():
            with pytest.raises(ValueError, match="Custom redirect called"):
                redirect("https://example.com")

    def test_redirect_with_app_custom_code(self):
        """Scenario 4: Calling flask.redirect with a custom status code inside an application context"""
        app = Flask(__name__)
        with app.app_context():
            response = redirect("https://example.com", 307)
            assert response.location == "https://example.com"
            assert response.status_code == 307

    def test_redirect_with_app_relative_location(self):
        """Scenario 5: Calling flask.redirect with a relative location inside an application context"""
        app = Flask(__name__)
        with app.app_context():
            response = redirect("/some-path")
            assert response.location == "/some-path"
            assert response.status_code == 302

    def test_redirect_no_app_custom_response(self):
        """Scenario 6: Calling flask.redirect with a non-default Response class when no app context is active"""
        class CustomResponse(BaseResponse):
            pass
        
        response = redirect("https://localhost", 302, Response=CustomResponse)
        assert response.location == "https://localhost"
        assert response.status_code == 302
        assert isinstance(response, CustomResponse)

    def test_redirect_with_app_custom_response_ignored(self):
        """Scenario 7: Calling flask.redirect with a non-default Response class when an app context is active"""
        app = Flask(__name__)
        class CustomResponse(BaseResponse):
            pass
        
        with app.app_context():
            response = redirect("https://example.com", 302, Response=CustomResponse)
            assert response.location == "https://example.com"
            assert response.status_code == 302
            # The response should use the app's response_class, not the custom one
            assert not isinstance(response, CustomResponse)
            assert isinstance(response, app.response_class)