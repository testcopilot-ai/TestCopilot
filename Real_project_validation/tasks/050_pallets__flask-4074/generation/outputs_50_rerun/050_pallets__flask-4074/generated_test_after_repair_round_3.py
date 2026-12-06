import pytest
from flask import Blueprint, Flask, url_for
from werkzeug.routing import BuildError


def test_url_for_same_blueprint_mounted_twice():
    """Test that url_for can distinguish a blueprint mounted two times with different url_prefix."""
    app = Flask(__name__)
    bp = Blueprint('foo', __name__)

    @bp.route('/')
    def func():
        return url_for('.func')

    app.register_blueprint(bp, url_prefix='/foo')
    app.register_blueprint(bp, url_prefix='/bar', name='bar')

    client = app.test_client()
    response_foo = client.get('/foo/')
    response_bar = client.get('/bar/')

    assert response_foo.data == b'/foo/', f"Expected '/foo/' but got {response_foo.data}"
    assert response_bar.data == b'/bar/', f"Expected '/bar/' but got {response_bar.data}"


def test_url_for_fully_qualified_endpoint_outside_request():
    """Test that url_for with fully qualified endpoint name raises BuildError when ambiguous."""
    app = Flask(__name__)
    bp = Blueprint('foo', __name__)

    @bp.route('/')
    def func():
        return 'test'

    app.register_blueprint(bp, url_prefix='/foo')
    app.register_blueprint(bp, url_prefix='/bar', name='bar')

    with app.app_context():
        with pytest.raises(BuildError):
            url_for('foo.func')


def test_url_for_fully_qualified_endpoint_inside_request():
    """Test that url_for with fully qualified endpoint name works correctly inside request context."""
    app = Flask(__name__)
    bp = Blueprint('foo', __name__)

    @bp.route('/')
    def func():
        return url_for('foo.func')

    app.register_blueprint(bp, url_prefix='/foo')
    app.register_blueprint(bp, url_prefix='/bar', name='bar')

    client = app.test_client()
    response_foo = client.get('/foo/')
    response_bar = client.get('/bar/')

    assert response_foo.data == b'/foo/', f"Expected '/foo/' but got {response_foo.data}"
    assert response_bar.data == b'/bar/', f"Expected '/bar/' but got {response_bar.data}"


def test_url_for_with_custom_name_option():
    """Test that using the 'name' option allows url_for to distinguish between registrations."""
    app = Flask(__name__)
    bp = Blueprint('foo', __name__)

    @bp.route('/')
    def func():
        return url_for('.func')

    app.register_blueprint(bp, url_prefix='/foo')
    app.register_blueprint(bp, url_prefix='/bar', name='bar')

    client = app.test_client()
    response_foo = client.get('/foo/')
    response_bar = client.get('/bar/')

    assert response_foo.data == b'/foo/', f"Expected '/foo/' but got {response_foo.data}"
    assert response_bar.data == b'/bar/', f"Expected '/bar/' but got {response_bar.data}"


def test_url_for_in_before_request_handler():
    """Test that url_for works correctly in a before_request handler for multiple registrations."""
    app = Flask(__name__)
    bp = Blueprint('foo', __name__)

    @bp.before_request
    def before_request():
        pass

    @bp.route('/')
    def func():
        return url_for('.func')

    app.register_blueprint(bp, url_prefix='/foo')
    app.register_blueprint(bp, url_prefix='/bar', name='bar')

    client = app.test_client()
    response_foo = client.get('/foo/')
    response_bar = client.get('/bar/')

    assert response_foo.data == b'/foo/', f"Expected '/foo/' but got {response_foo.data}"
    assert response_bar.data == b'/bar/', f"Expected '/bar/' but got {response_bar.data}"


def test_url_for_in_template():
    """Test that url_for works correctly in a template for multiple registrations."""
    app = Flask(__name__)
    bp = Blueprint('foo', __name__)

    @bp.route('/')
    def func():
        from flask import render_template_string
        return render_template_string('{{ url_for(".func") }}')

    app.register_blueprint(bp, url_prefix='/foo')
    app.register_blueprint(bp, url_prefix='/bar', name='bar')

    client = app.test_client()
    response_foo = client.get('/foo/')
    response_bar = client.get('/bar/')

    assert response_foo.data == b'/foo/', f"Expected '/foo/' but got {response_foo.data}"
    assert response_bar.data == b'/bar/', f"Expected '/bar/' but got {response_bar.data}"


def test_url_for_in_error_handler():
    """Test that url_for works correctly in an error handler for multiple registrations."""
    app = Flask(__name__)
    bp = Blueprint('foo', __name__)

    @bp.route('/')
    def func():
        raise Exception('test error')

    @bp.errorhandler(Exception)
    def handle_error(e):
        return url_for('.func')

    app.register_blueprint(bp, url_prefix='/foo')
    app.register_blueprint(bp, url_prefix='/bar', name='bar')

    client = app.test_client()
    response_foo = client.get('/foo/')
    response_bar = client.get('/bar/')

    assert response_foo.data == b'/foo/', f"Expected '/foo/' but got {response_foo.data}"
    assert response_bar.data == b'/bar/', f"Expected '/bar/' but got {response_bar.data}"


def test_unique_blueprint_names():
    """Test that registering the same blueprint with the same name warns, and different names work."""
    app = Flask(__name__)
    bp = Blueprint("bp", __name__)
    bp2 = Blueprint("bp", __name__)

    app.register_blueprint(bp)

    with pytest.warns(UserWarning):
        app.register_blueprint(bp)  # same bp, same name, warning

    app.register_blueprint(bp, name="again")  # same bp, different name, ok

    with pytest.raises(ValueError):
        app.register_blueprint(bp2)  # different bp, same name, error

    app.register_blueprint(bp2, name="alt")  # different bp, different name, ok


def test_self_registration():
    """Test that a blueprint cannot register itself."""
    bp = Blueprint("bp", __name__)
    with pytest.raises(ValueError):
        bp.register_blueprint(bp)


def test_blueprint_renaming():
    """Test that blueprints can be renamed and nested with unique names."""
    app = Flask(__name__)
    bp = Blueprint("bp", __name__)
    bp2 = Blueprint("bp2", __name__)

    @bp.get("/")
    def index():
        return flask.request.endpoint

    @bp2.get("/")
    def index2():
        return flask.request.endpoint

    bp.register_blueprint(bp2, url_prefix="/a", name="sub")
    app.register_blueprint(bp, url_prefix="/a")
    app.register_blueprint(bp, url_prefix="/b", name="alt")

    client = app.test_client()
    assert client.get("/a/").data == b"bp.index"
    assert client.get("/b/").data == b"alt.index"
    assert client.get("/a/a/").data == b"bp.sub.index2"
    assert client.get("/b/a/").data == b"alt.sub.index2"