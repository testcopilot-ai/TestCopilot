import os
import json
import pytest

import flask


def test_config_from_file_toml():
    """Scenario 1: Loading a TOML config file with binary mode using tomllib.load"""
    tomllib = pytest.importorskip("tomllib", reason="tomllib added in 3.11")
    app = flask.Flask(__name__)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    app.config.from_file(
        os.path.join(current_dir, "static", "config.toml"), tomllib.load, text=False
    )
    assert app.config["TEST_KEY"] == "foo"
    assert app.config["SECRET_KEY"] == "config"


def test_config_from_file_json_default_text():
    """Scenario 2: Loading a JSON config file with default text mode using json.load"""
    app = flask.Flask(__name__)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    app.config.from_file(os.path.join(current_dir, "static", "config.json"), json.load)
    assert app.config["TEST_KEY"] == "foo"
    assert app.config["SECRET_KEY"] == "config"


def test_config_from_file_toml_text_mode_raises():
    """Scenario 3: Loading a TOML config file with text mode (incorrect usage)"""
    tomllib = pytest.importorskip("tomllib", reason="tomllib added in 3.11")
    app = flask.Flask(__name__)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    with pytest.raises(TypeError) as excinfo:
        app.config.from_file(
            os.path.join(current_dir, "static", "config.toml"), tomllib.load
        )
    assert "binary mode" in str(excinfo.value)


def test_config_from_file_custom_binary_loader():
    """Scenario 4: Loading a config file with a custom loader that expects binary mode"""
    def custom_binary_loader(file_obj):
        content = file_obj.read()
        if isinstance(content, bytes):
            return {"loaded": "binary"}
        raise TypeError("Expected binary mode")

    app = flask.Flask(__name__)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    app.config.from_file(
        os.path.join(current_dir, "static", "config.toml"),
        custom_binary_loader,
        text=False
    )
    assert app.config["loaded"] == "binary"


def test_config_from_file_custom_text_loader():
    """Scenario 5: Loading a config file with a custom loader that expects text mode"""
    def custom_text_loader(file_obj):
        content = file_obj.read()
        if isinstance(content, str):
            return {"loaded": "text"}
        raise TypeError("Expected text mode")

    app = flask.Flask(__name__)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    app.config.from_file(
        os.path.join(current_dir, "static", "config.json"),
        custom_text_loader,
        text=True
    )
    assert app.config["loaded"] == "text"


def test_config_from_file_silent_binary_nonexistent():
    """Scenario 6: Loading a non-existent file with silent=True and binary mode"""
    tomllib = pytest.importorskip("tomllib", reason="tomllib added in 3.11")
    app = flask.Flask(__name__)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    result = app.config.from_file(
        os.path.join(current_dir, "static", "nonexistent.toml"),
        tomllib.load,
        silent=True,
        text=False
    )
    assert not result


def test_config_from_file_nonsilent_binary_nonexistent():
    """Scenario 7: Loading a non-existent file with silent=False and binary mode"""
    tomllib = pytest.importorskip("tomllib", reason="tomllib added in 3.11")
    app = flask.Flask(__name__)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    with pytest.raises(FileNotFoundError):
        app.config.from_file(
            os.path.join(current_dir, "static", "nonexistent.toml"),
            tomllib.load,
            silent=False,
            text=False
        )