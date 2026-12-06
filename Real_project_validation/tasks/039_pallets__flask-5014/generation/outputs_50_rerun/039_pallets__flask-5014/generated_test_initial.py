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

def test_none_name_not_allowed():
    """Test that creating a Blueprint with None as name raises ValueError."""
    with pytest.raises(ValueError):
        flask.Blueprint(None, __name__)  # type: ignore

def test_dot_name_not_allowed():
    """Test that creating a Blueprint with a name containing a dot raises ValueError."""
    with pytest.raises(ValueError):
        flask.Blueprint(".", __name__)

def test_valid_name_allowed():
    """Test that creating a Blueprint with a valid non-empty name succeeds."""
    bp = flask.Blueprint("my_blueprint", __name__)
    assert bp.name == "my_blueprint"

def test_empty_name_prevents_registration():
    """Test that a Blueprint with an empty name cannot be created, preventing registration issues."""
    with pytest.raises(ValueError):
        flask.Blueprint("", __name__)
    # If creation fails, registration never happens, so no further test needed.

def test_whitespace_name_after_strip_not_allowed():
    """Test that creating a Blueprint with a name that is empty after stripping whitespace raises ValueError."""
    with pytest.raises(ValueError):
        flask.Blueprint(" ", __name__)