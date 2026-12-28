import pytest
import flask

def test_blueprint_empty_name_raises_value_error():
    """Test that creating a Blueprint with an empty name raises ValueError."""
    with pytest.raises(ValueError, match="'name' may not be empty."):
        flask.Blueprint("", __name__)

def test_blueprint_empty_name_after_trimming_raises_value_error():
    """Test that a name consisting only of whitespace is still considered empty."""
    with pytest.raises(ValueError, match="'name' may not be empty."):
        flask.Blueprint("   ", __name__)

def test_blueprint_none_name_raises_value_error():
    """Test that None as name raises ValueError."""
    with pytest.raises(ValueError, match="'name' may not be empty."):
        flask.Blueprint(None, __name__)

def test_blueprint_valid_name_does_not_raise():
    """Test that a valid non-empty name does not raise ValueError."""
    bp = flask.Blueprint("test", __name__)
    assert bp.name == "test"

def test_blueprint_register_with_empty_name_fails():
    """Test that registering a blueprint with empty name on app fails."""
    app = flask.Flask(__name__)
    with pytest.raises(ValueError, match="'name' may not be empty."):
        bp = flask.Blueprint("", __name__)
        app.register_blueprint(bp)