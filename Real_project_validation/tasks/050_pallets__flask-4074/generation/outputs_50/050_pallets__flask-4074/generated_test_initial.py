import pytest
from flask import Blueprint, Flask, url_for, request

class TestBlueprintMultipleRegistration:
    """Regression tests for url_for with same blueprint registered multiple times."""

    def test_url_for_relative_second_registration(self):
        """Scenario 1: url_for('.func') from second registration should return its URL."""
        app = Flask(__name__)
        bp = Blueprint('foo', __name__)

        @bp.route('/')
        def func():
            return url_for('.func')

        app.register_blueprint(bp, url_prefix='/foo')
        app.register_blueprint(bp, url_prefix='/bar')

        with app.test_client() as client:
            response = client.get('/bar/')
            # Buggy version returns '/foo/', expected '/bar/'
            assert response.data.decode() == '/bar/', \
                f"Expected '/bar/' but got '{response.data.decode()}'"

    def test_url_for_relative_first_registration(self):
        """Scenario 2: url_for('.func') from first registration should return its URL."""
        app = Flask(__name__)
        bp = Blueprint('foo', __name__)

        @bp.route('/')
        def func():
            return url_for('.func')

        app.register_blueprint(bp, url_prefix='/foo')
        app.register_blueprint(bp, url_prefix='/bar')

        with app.test_client() as client:
            response = client.get('/foo/')
            assert response.data.decode() == '/foo/', \
                f"Expected '/foo/' but got '{response.data.decode()}'"

    def test_url_for_absolute_outside_request(self):
        """Scenario 3: url_for('foo.func') outside request should raise error due to ambiguity."""
        app = Flask(__name__)
        bp = Blueprint('foo', __name__)

        @bp.route('/')
        def func():
            return 'test'

        app.register_blueprint(bp, url_prefix='/foo')
        app.register_blueprint(bp, url_prefix='/bar')

        with app.app_context():
            with pytest.raises(Exception) as excinfo:
                url_for('foo.func')
            # Buggy version might not raise, but should due to ambiguous endpoint
            assert 'foo.func' in str(excinfo.value)

    def test_url_for_absolute_inside_request_second(self):
        """Scenario 4: url_for('foo.func') inside request to second registration should return its URL."""
        app = Flask(__name__)
        bp = Blueprint('foo', __name__)

        @bp.route('/')
        def func():
            return url_for('foo.func')

        app.register_blueprint(bp, url_prefix='/foo')
        app.register_blueprint(bp, url_prefix='/bar')

        with app.test_client() as client:
            response = client.get('/bar/')
            # Buggy version returns '/foo/', expected '/bar/'
            assert response.data.decode() == '/bar/', \
                f"Expected '/bar/' but got '{response.data.decode()}'"

    def test_correct_view_called_for_each_registration(self):
        """Scenario 5: Correct view function is called for each registration."""
        app = Flask(__name__)
        bp = Blueprint('foo', __name__)

        @bp.route('/')
        def func():
            return request.endpoint

        app.register_blueprint(bp, url_prefix='/foo')
        app.register_blueprint(bp, url_prefix='/bar')

        with app.test_client() as client:
            response_foo = client.get('/foo/')
            response_bar = client.get('/bar/')
            # Both should return different endpoints if registered with unique names
            # Buggy version might return same endpoint for both
            assert response_foo.data.decode() != response_bar.data.decode(), \
                "Endpoints should be different for different registrations"

    def test_url_for_relative_nested_blueprint(self):
        """Scenario 6: url_for('.child_endpoint') from nested blueprint second registration."""
        app = Flask(__name__)
        parent = Blueprint('parent', __name__)
        child = Blueprint('child', __name__)

        @child.route('/')
        def child_func():
            return url_for('.child_func')

        parent.register_blueprint(child, url_prefix='/child')
        app.register_blueprint(parent, url_prefix='/a')
        app.register_blueprint(parent, url_prefix='/b')

        with app.test_client() as client:
            response = client.get('/b/child/')
            # Buggy version might return '/a/child/', expected '/b/child/'
            assert response.data.decode() == '/b/child/', \
                f"Expected '/b/child/' but got '{response.data.decode()}'"

    def test_url_for_relative_multiple_routes(self):
        """Scenario 7: url_for('.func') from different route in second registration."""
        app = Flask(__name__)
        bp = Blueprint('foo', __name__)

        @bp.route('/')
        def func():
            return 'func'

        @bp.route('/other')
        def other():
            return url_for('.func')

        app.register_blueprint(bp, url_prefix='/foo')
        app.register_blueprint(bp, url_prefix='/bar')

        with app.test_client() as client:
            response = client.get('/bar/other')
            # Buggy version returns '/foo/', expected '/bar/'
            assert response.data.decode() == '/bar/', \
                f"Expected '/bar/' but got '{response.data.decode()}'"