import os
import sys
import json
import pytest
import flask


def test_config_from_file_toml():
    """Test that from_file works with tomllib.load and text=False."""
    tomllib = pytest.importorskip("tomllib", reason="tomllib added in 3.11")
    app = flask.Flask(__name__)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    app.config.from_file(
        os.path.join(current_dir, "static", "config.toml"), tomllib.load, text=False
    )
    assert app.config["TEST_KEY"] == "foo"
    assert app.config["SECRET_KEY"] == "config"


def test_config_from_file_toml_text_default():
    """Test that from_file with tomllib.load and default text=True raises TypeError."""
    tomllib = pytest.importorskip("tomllib", reason="tomllib added in 3.11")
    app = flask.Flask(__name__)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    with pytest.raises(TypeError):
        app.config.from_file(
            os.path.join(current_dir, "static", "config.toml"), tomllib.load
        )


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