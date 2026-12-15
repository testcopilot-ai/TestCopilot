import pytest
from flask import Flask, redirect, url_for, current_app

class TestFlaskRedirect:
    def test_redirect_is_callable_on_app(self):
        """Test that redirect is accessible as a method on the Flask app object"""
        app = Flask(__name__)
        with app.app_context():
            response = app.redirect(url_for('index'))
            assert response.status_code == 302
            assert response.location == '/'

    def test_redirect_uses_current_app_when_called_as_function(self):
        """Test that flask.redirect uses current_app's redirect method"""
        app = Flask(__name__)
        with app.app_context():
            response = redirect(url_for('index'))
            assert response.status_code == 302
            assert response.location == '/'

    def test_redirect_works_without_app_context(self):
        """Test that redirect works without app context (should use default)"""
        response = redirect('http://example.com')
        assert response.status_code == 302
        assert response.location == 'http://example.com'

    def test_custom_redirect_behavior(self):
        """Test that overriding redirect method on app works"""
        app = Flask(__name__)
        
        class CustomResponse:
            def __init__(self, location, code=302):
                self.status_code = code
                self.location = location
        
        original_redirect = app.redirect
        app.redirect = lambda location, code=302: CustomResponse(location, code)
        
        with app.app_context():
            response = redirect('/custom')
            assert isinstance(response, CustomResponse)
            assert response.location == '/custom'
            assert response.status_code == 302
        
        # Restore original redirect
        app.redirect = original_redirect

    def test_redirect_with_different_status_codes(self):
        """Test that redirect works with different HTTP status codes"""
        app = Flask(__name__)
        with app.app_context():
            response_301 = app.redirect(url_for('index'), 301)
            assert response_301.status_code == 301
            assert response_301.location == '/'
            
            response_302 = app.redirect(url_for('index'), 302)
            assert response_302.status_code == 302
            assert response_302.location == '/'
            
            response_303 = app.redirect(url_for('index'), 303)
            assert response_303.status_code == 303
            assert response_303.location == '/'

    def test_redirect_with_external_url(self):
        """Test that redirect works with external URLs"""
        app = Flask(__name__)
        with app.app_context():
            response = app.redirect('https://example.com')
            assert response.status_code == 302
            assert response.location == 'https://example.com'

    def test_redirect_uses_app_redirect_when_in_context(self):
        """Test that flask.redirect function uses app.redirect when in app context"""
        app = Flask(__name__)
        
        # Create a custom redirect that returns a special marker
        custom_responses = []
        original_redirect = app.redirect
        app.redirect = lambda location, code=302: custom_responses.append((location, code)) or original_redirect(location, code)
        
        with app.app_context():
            redirect('/test')
            assert len(custom_responses) == 1
            assert custom_responses[0][0] == '/test'
            assert custom_responses[0][1] == 302
        
        app.redirect = original_redirect

    def test_redirect_with_endpoint_and_arguments(self):
        """Test that redirect works with endpoint and arguments"""
        app = Flask(__name__)
        
        @app.route('/user/<username>')
        def user_profile(username):
            return f"User: {username}"
        
        with app.app_context():
            response = app.redirect(url_for('user_profile', username='john'))
            assert response.status_code == 302
            assert response.location == '/user/john'

    def test_redirect_returns_response_object(self):
        """Test that redirect returns a proper Response object"""
        app = Flask(__name__)
        with app.app_context():
            response = app.redirect('/')
            from flask import Response
            assert isinstance(response, Response)
            assert response.status_code == 302
            assert response.headers['Location'] == '/'

    def test_redirect_with_anchor(self):
        """Test that redirect works with anchor"""
        app = Flask(__name__)
        with app.app_context():
            response = app.redirect(url_for('index', _anchor='section'))
            assert response.status_code == 302
            assert response.location == '/#section'
