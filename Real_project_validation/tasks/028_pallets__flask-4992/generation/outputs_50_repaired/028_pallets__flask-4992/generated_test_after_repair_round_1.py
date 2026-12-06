import os
import json
import pytest
import flask


def test_config_from_file_toml():
    """Test that from_file works with tomllib.load and text=False."""
    tomllib = pytest.importorskip("tomllib", reason="tomllib added in 3.11")
    app = flask.Flask(__name__)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(current_dir, "..", "static", "config.toml")
    app.config.from_file(config_path, tomllib.load, text=False)
    assert app.config["TEST_KEY"] == "foo"
    assert app.config["SECRET_KEY"] == "config"


def test_config_from_file_json():
    """Test that from_file still works with json.load (text mode default)."""
    app = flask.Flask(__name__)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(current_dir, "..", "static", "config.json")
    app.config.from_file(config_path, json.load)
    assert app.config["TEST_KEY"] == "foo"
    assert app.config["SECRET_KEY"] == "config"


def test_config_from_file_text_false_with_text_loader():
    """Test that using text=False with a text-mode loader raises TypeError."""
    app = flask.Flask(__name__)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(current_dir, "..", "static", "config.json")
    with pytest.raises(TypeError):
        app.config.from_file(config_path, json.load, text=False)


def test_config_from_file_silent_missing_binary():
    """Test silent=True with text=False and missing file returns False."""
    app = flask.Flask(__name__)
    result = app.config.from_file(
        "nonexistent.toml", lambda f: {"key": "value"}, silent=True, text=False
    )
    assert result is False


def test_config_from_file_nonsilent_missing_binary():
    """Test silent=False with text=False and missing file raises OSError."""
    app = flask.Flask(__name__)
    with pytest.raises(OSError):
        app.config.from_file(
            "nonexistent.toml", lambda f: {"key": "value"}, silent=False, text=False
        )