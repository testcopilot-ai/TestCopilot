import pytest
from flask import Blueprint, Flask, url_for, request


def test_blueprint_mounted_twice_relative_url_for():
    """Test that url_for with relative endpoint works for both mounts of the same blueprint."""
    bp = Blueprint('foo', __name__)

    @bp.route('/')
    def func():
        return url_for('.func')

    app = Flask(__name__)
    app.register_blueprint(bp, url_prefix='/foo')
    app.register_blueprint(bp, url_prefix='/bar')

    client = app.test_client()
    
    # Both should return the URL for their respective mount point
    response1 = client.get('/foo/')
    assert response1.data == b'/foo/'
    
    response2 = client.get('/bar/')
    assert response2.data == b'/bar/'


def test_blueprint_mounted_twice_with_names_relative_url_for():
    """Test that url_for with relative endpoint works when using explicit names."""
    bp = Blueprint('foo', __name__)

    @bp.route('/')
    def func():
        return url_for('.func')

    app = Flask(__name__)
    app.register_blueprint(bp, name='first', url_prefix='/foo')
    app.register_blueprint(bp, name='second', url_prefix='/bar')

    client = app.test_client()
    
    response1 = client.get('/foo/')
    assert response1.data == b'/foo/'
    
    response2 = client.get('/bar/')
    assert response2.data == b'/bar/'


def test_blueprint_mounted_twice_absolute_url_for():
    """Test that url_for with absolute endpoint works for both mounts."""
    bp = Blueprint('foo', __name__)

    @bp.route('/')
    def func():
        return url_for('foo.func')

    app = Flask(__name__)
    app.register_blueprint(bp, url_prefix='/foo')
    app.register_blueprint(bp, url_prefix='/bar')

    client = app.test_client()
    
    # Without unique names, absolute url_for should still work
    response1 = client.get('/foo/')
    assert response1.data == b'/foo/'
    
    response2 = client.get('/bar/')
    assert response2.data == b'/bar/'


def test_blueprint_mounted_twice_with_names_absolute_url_for():
    """Test that url_for with absolute endpoint works with explicit names."""
    bp = Blueprint('foo', __name__)

    @bp.route('/')
    def func():
        return url_for('first.func')

    @bp.route('/second')
    def second():
        return url_for('second.func')

    app = Flask(__name__)
    app.register_blueprint(bp, name='first', url_prefix='/foo')
    app.register_blueprint(bp, name='second', url_prefix='/bar')

    client = app.test_client()
    
    response1 = client.get('/foo/')
    assert response1.data == b'/foo/'
    
    response2 = client.get('/bar/second')
    assert response2.data == b'/bar/'


def test_blueprint_mounted_twice_request_blueprint_property():
    """Test that request.blueprint returns the correct name for each mount."""
    bp = Blueprint('foo', __name__)

    @bp.route('/')
    def func():
        return request.blueprint

    app = Flask(__name__)
    app.register_blueprint(bp, name='first', url_prefix='/foo')
    app.register_blueprint(bp, name='second', url_prefix='/bar')

    client = app.test_client()
    
    response1 = client.get('/foo/')
    assert response1.data == b'first'
    
    response2 = client.get('/bar/')
    assert response2.data == b'second'


def test_blueprint_mounted_twice_request_blueprints_property():
    """Test that request.blueprints returns the correct list for each mount."""
    bp = Blueprint('foo', __name__)

    @bp.route('/')
    def func():
        return ','.join(request.blueprints)

    app = Flask(__name__)
    app.register_blueprint(bp, name='first', url_prefix='/foo')
    app.register_blueprint(bp, name='second', url_prefix='/bar')

    client = app.test_client()
    
    response1 = client.get('/foo/')
    assert response1.data == b'first'
    
    response2 = client.get('/bar/')
    assert response2.data == b'second'