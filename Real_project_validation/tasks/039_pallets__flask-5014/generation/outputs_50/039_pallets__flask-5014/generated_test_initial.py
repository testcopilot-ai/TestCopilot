import pytest
import flask

def test_empty_name_not_allowed():
    """Test that creating a Blueprint with an empty string name raises ValueError."""
    with pytest.raises(ValueError, match="'name' may not be empty."):
        flask.Blueprint("", __name__)

def test_whitespace_name_not_allowed():
    """Test that creating a Blueprint with a whitespace-only name raises ValueError."""
    with pytest.raises(ValueError, match="'name' may not be empty."):
        flask.Blueprint("   ", __name__)

def test_none_name_not_allowed():
    """Test that creating a Blueprint with None as name raises ValueError."""
    with pytest.raises(ValueError, match="'name' may not be empty."):
        flask.Blueprint(None, __name__)

def test_single_character_name_allowed():
    """Test that creating a Blueprint with a single character name succeeds."""
    bp = flask.Blueprint("a", __name__)
    assert bp.name == "a"

def test_dot_name_not_allowed():
    """Test that creating a Blueprint with a dot in the name raises ValueError."""
    with pytest.raises(ValueError, match="'name' may not contain a dot '.' character."):
        flask.Blueprint("my.blueprint", __name__)

def test_register_empty_name_blueprint():
    """Test that registering a Blueprint with an empty name on an app fails."""
    app = flask.Flask(__name__)
    bp = flask.Blueprint("", __name__)
    with pytest.raises(ValueError, match="'name' may not be empty."):
        app.register_blueprint(bp)

def test_empty_name_via_subclass():
    """Test that creating a subclass of Blueprint with empty name still raises ValueError."""
    class CustomBlueprint(flask.Blueprint):
        pass
    
    with pytest.raises(ValueError, match="'name' may not be empty."):
        CustomBlueprint("", __name__)