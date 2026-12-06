import pytest
import flask

def test_empty_name_not_allowed(app, client):
    """Test that creating a Blueprint with an empty string name raises ValueError."""
    with pytest.raises(ValueError):
        flask.Blueprint("", __name__)