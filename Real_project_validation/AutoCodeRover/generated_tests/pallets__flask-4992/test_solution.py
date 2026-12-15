import pytest
import os
import tempfile
import json
import toml
from flask import Flask, Config

# Helper to create a temporary config file
@pytest.fixture
def temp_config_file():
    """Create a temporary config file and return its path."""
    tmpdir = tempfile.mkdtemp()
    config_path = os.path.join(tmpdir, "test_config.toml")
    config_data = {"TEST_KEY": "test_value", "NUMBER": 42}
    with open(config_path, "w") as f:
        toml.dump(config_data, f)
    yield config_path
    # Cleanup
    os.remove(config_path)
    os.rmdir(tmpdir)

@pytest.fixture
def app():
    """Create a Flask app instance."""
    return Flask(__name__)

def test_from_file_with_binary_mode_toml(app, temp_config_file):
    """Test that from_file works with binary mode for TOML files."""
    # This should work with the new mode parameter
    app.config.from_file(temp_config_file, toml.load, mode="rb")
    assert app.config["TEST_KEY"] == "test_value"
    assert app.config["NUMBER"] == 42

def test_from_file_default_text_mode_json(app):
    """Test that default text mode still works for JSON files."""
    tmpdir = tempfile.mkdtemp()
    config_path = os.path.join(tmpdir, "test_config.json")
    config_data = {"JSON_KEY": "json_value"}
    with open(config_path, "w") as f:
        json.dump(config_data, f)
    
    # Default mode should be 'r' (text mode)
    app.config.from_file(config_path, json.load)
    assert app.config["JSON_KEY"] == "json_value"
    
    os.remove(config_path)
    os.rmdir(tmpdir)

def test_from_file_with_explicit_text_mode(app, temp_config_file):
    """Test that explicit text mode works for TOML files (should fail with tomllib)."""
    # This should fail because tomllib requires binary mode
    with pytest.raises(TypeError):
        app.config.from_file(temp_config_file, toml.load, mode="r")

def test_from_file_with_binary_mode_and_custom_loader(app):
    """Test binary mode with a custom loader that expects binary input."""
    tmpdir = tempfile.mkdtemp()
    config_path = os.path.join(tmpdir, "test_config.bin")
    config_data = b'{"BINARY_KEY": "binary_value"}'
    with open(config_path, "wb") as f:
        f.write(config_data)
    
    def binary_json_loader(file_obj):
        import json
        return json.load(file_obj)
    
    app.config.from_file(config_path, binary_json_loader, mode="rb")
    assert app.config["BINARY_KEY"] == "binary_value"
    
    os.remove(config_path)
    os.rmdir(tmpdir)

def test_from_file_with_mode_parameter_preserves_root_path(app, temp_config_file):
    """Test that mode parameter doesn't break root_path resolution."""
    # Set a custom root_path
    app.config.root_path = os.path.dirname(temp_config_file)
    filename = os.path.basename(temp_config_file)
    
    app.config.from_file(filename, toml.load, mode="rb")
    assert app.config["TEST_KEY"] == "test_value"
    assert app.config["NUMBER"] == 42

def test_from_file_with_invalid_mode(app, temp_config_file):
    """Test that invalid mode raises appropriate error."""
    with pytest.raises(ValueError, match="Invalid mode"):
        app.config.from_file(temp_config_file, toml.load, mode="invalid")

def test_from_file_with_silent_mode_and_binary(app, temp_config_file):
    """Test that silent parameter works with binary mode."""
    # Test with existing file
    result = app.config.from_file(temp_config_file, toml.load, mode="rb", silent=True)
    assert result is True
    assert app.config["TEST_KEY"] == "test_value"
    
    # Test with non-existing file
    result = app.config.from_file("nonexistent.toml", toml.load, mode="rb", silent=True)
    assert result is False

def test_from_file_with_binary_mode_and_encoding(app):
    """Test that binary mode doesn't interfere with encoding parameter."""
    tmpdir = tempfile.mkdtemp()
    config_path = os.path.join(tmpdir, "test_config.toml")
    config_data = {"UNICODE_KEY": "üñîçødé"}
    with open(config_path, "w", encoding="utf-8") as f:
        toml.dump(config_data, f)
    
    # Binary mode should ignore encoding parameter
    app.config.from_file(config_path, toml.load, mode="rb")
    assert app.config["UNICODE_KEY"] == "üñîçødé"
    
    os.remove(config_path)
    os.rmdir(tmpdir)
