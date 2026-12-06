import pytest
import flask

def test_empty_name_not_allowed():
    """Test that creating a Blueprint with an empty name raises ValueError."""
    with pytest.raises(ValueError):
        flask.Blueprint("", __name__)

def test_whitespace_name_not_allowed():
    """Test that creating a Blueprint with a whitespace-only name raises ValueError."""
    with pytest.raises(ValueError):
        flask.Blueprint("   ", __name__)

def test_dot_name_not_allowed():
    """Test that creating a Blueprint with a name containing a dot raises ValueError."""
    with pytest.raises(ValueError):
        flask.Blueprint(".", __name__)

def test_valid_name_allowed():
    """Test that creating a Blueprint with a valid non-empty name succeeds."""
    bp = flask.Blueprint("my_blueprint", __name__)
    assert bp.name == "my_blueprint"