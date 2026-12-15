import pytest
from flask import Blueprint, Flask, url_for

def create_app():
    bp = Blueprint('foo', __name__)
    
    @bp.route('/')
    def func():
        return url_for('.func')
    
    app = Flask(__name__)
    app.register_blueprint(bp, url_prefix='/foo')
    app.register_blueprint(bp, url_prefix='/bar')
    return app

@pytest.fixture
def app():
    return create_app()

@pytest.fixture
def client(app):
    return app.test_client()

def test_foo_blueprint_returns_correct_url(client):
    response = client.get('/foo/')
    assert response.data == b'/foo/'

def test_bar_blueprint_returns_correct_url(client):
    response = client.get('/bar/')
    assert response.data == b'/bar/'

def test_foo_and_bar_return_different_urls(client):
    foo_response = client.get('/foo/')
    bar_response = client.get('/bar/')
    assert foo_response.data != bar_response.data

def test_foo_blueprint_url_not_equal_to_bar(client):
    response = client.get('/foo/')
    assert response.data != b'/bar/'

def test_bar_blueprint_url_not_equal_to_foo(client):
    response = client.get('/bar/')
    assert response.data != b'/foo/'

def test_multiple_requests_to_foo_consistent(client):
    response1 = client.get('/foo/')
    response2 = client.get('/foo/')
    assert response1.data == response2.data

def test_multiple_requests_to_bar_consistent(client):
    response1 = client.get('/bar/')
    response2 = client.get('/bar/')
    assert response1.data == response2.data

def test_foo_blueprint_returns_200(client):
    response = client.get('/foo/')
    assert response.status_code == 200

def test_bar_blueprint_returns_200(client):
    response = client.get('/bar/')
    assert response.status_code == 200
