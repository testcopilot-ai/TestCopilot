import pytest
import flask

def test_empty_name_not_allowed():
    """Test that creating a Blueprint with an empty string name raises ValueError."""
    with pytest.raises(ValueError, match="'name' may not be empty."):
        flask.Blueprint("", __name__)