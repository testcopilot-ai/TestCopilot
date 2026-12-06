import pytest
import flask

def test_empty_name_not_allowed():
    """Test that creating a Blueprint with an empty string name raises ValueError."""
    with pytest.raises(ValueError, match="'name' may not be empty."):
        flask.Blueprint("", __name__)

def test_single_character_name_allowed():
    """Test that creating a Blueprint with a single character name succeeds."""
    bp = flask.Blueprint("a", __name__)
    assert bp.name == "a"

def test_dot_name_not_allowed():
    """Test that creating a Blueprint with a dot in the name raises ValueError."""
    with pytest.raises(ValueError, match="'name' may not contain a dot '.' character."):
        flask.Blueprint("my.blueprint", __name__)