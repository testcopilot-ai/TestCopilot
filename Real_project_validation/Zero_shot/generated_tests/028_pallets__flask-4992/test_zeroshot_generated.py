import os
import tempfile
import pytest
from flask import Flask


def test_config_from_file_text_mode_default():
    """Test that from_file opens in text mode by default (backward compatibility)."""
    app = Flask(__name__)
    
    # Create a temporary JSON config file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        f.write('{"TEST_KEY": "foo", "SECRET_KEY": "config"}')
        temp_path = f.name
    
    try:
        import json
        app.config.from_file(temp_path, json.load)
        assert app.config['TEST_KEY'] == 'foo'
        assert app.config['SECRET_KEY'] == 'config'
    finally:
        os.unlink(temp_path)


def test_config_from_file_binary_mode_toml():
    """Test that from_file can open in binary mode for TOML files."""
    tomllib = pytest.importorskip("tomllib", reason="tomllib added in Python 3.11")
    app = Flask(__name__)
    
    # Create a temporary TOML config file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.toml', delete=False) as f:
        f.write('TEST_KEY = "foo"\nSECRET_KEY = "config"\n')
        temp_path = f.name
    
    try:
        app.config.from_file(temp_path, tomllib.load, text=False)
        assert app.config['TEST_KEY'] == 'foo'
        assert app.config['SECRET_KEY'] == 'config'
    finally:
        os.unlink(temp_path)


def test_config_from_file_binary_mode_fails_with_text():
    """Test that tomllib.load fails when file is opened in text mode (the bug)."""
    tomllib = pytest.importorskip("tomllib", reason="tomllib added in Python 3.11")
    app = Flask(__name__)
    
    # Create a temporary TOML config file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.toml', delete=False) as f:
        f.write('TEST_KEY = "foo"\n')
        temp_path = f.name
    
    try:
        # This should raise TypeError because tomllib needs binary mode
        with pytest.raises(TypeError, match="binary mode"):
            app.config.from_file(temp_path, tomllib.load)  # text=True by default
    finally:
        os.unlink(temp_path)


def test_config_from_file_silent_binary_mode():
    """Test that silent mode works with binary file opening."""
    tomllib = pytest.importorskip("tomllib", reason="tomllib added in Python 3.11")
    app = Flask(__name__)
    
    # Non-existent file
    result = app.config.from_file("/nonexistent/config.toml", tomllib.load, silent=True, text=False)
    assert result is False


def test_config_from_file_text_mode_json():
    """Test that JSON loading still works with text mode (backward compatibility)."""
    app = Flask(__name__)
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        f.write('{"TEST_KEY": "foo"}')
        temp_path = f.name
    
    try:
        import json
        app.config.from_file(temp_path, json.load, text=True)
        assert app.config['TEST_KEY'] == 'foo'
    finally:
        os.unlink(temp_path)