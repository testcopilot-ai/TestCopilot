import pytest
import flask

def test_empty_name_not_allowed():
    """Test that creating a Blueprint with an empty name raises ValueError."""
    with pytest.raises(ValueError):
        flask.Blueprint("", __name__)