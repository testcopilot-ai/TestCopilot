import pytest
from flask import Blueprint

def test_blueprint_empty_name_raises_value_error():
    with pytest.raises(ValueError):
        Blueprint("", __name__)

def test_blueprint_whitespace_name_raises_value_error():
    with pytest.raises(ValueError):
        Blueprint("   ", __name__)

def test_blueprint_none_name_raises_value_error():
    with pytest.raises(ValueError):
        Blueprint(None, __name__)

def test_blueprint_valid_name_does_not_raise():
    try:
        bp = Blueprint("valid_name", __name__)
    except ValueError:
        pytest.fail("Blueprint with valid name raised ValueError unexpectedly")

def test_blueprint_empty_name_after_strip_raises_value_error():
    with pytest.raises(ValueError):
        Blueprint("\t\n ", __name__)

def test_blueprint_empty_name_in_register_raises_value_error():
    bp = Blueprint("test", __name__)
    with pytest.raises(ValueError):
        bp.register(Blueprint("", __name__), url_prefix="/test")

def test_blueprint_name_is_not_empty_string():
    bp = Blueprint("my_blueprint", __name__)
    assert bp.name == "my_blueprint"
    assert len(bp.name) > 0
