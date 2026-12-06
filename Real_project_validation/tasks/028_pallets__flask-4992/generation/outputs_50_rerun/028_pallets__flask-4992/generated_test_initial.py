import os
import sys
import tempfile
import json
import pytest
from flask import Flask, Config

# Helper to create a temporary config file with given content and mode
def _create_temp_config(content, suffix=".json"):
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=suffix, delete=False)
    tmp.write(content)
    tmp.close()
    return tmp.name

class TestConfigFromFileMode:
    """Regression tests for adding a file mode parameter to Config.from_file()"""

    def test_binary_loader_without_mode_raises_typeerror(self):
        """Scenario 1: Binary-mode loader (e.g., tomllib.load) without mode parameter should fail."""
        app = Flask(__name__)
        # Create a minimal TOML-like file (binary loaders expect bytes)
        tmp_path = _create_temp_config('key="value"', suffix=".toml")
        try:
            # Use a loader that expects binary mode (simulate tomllib.load)
            def binary_loader(f):
                # This will fail if f is opened in text mode
                if hasattr(f, 'mode') and 'b' not in f.mode:
                    raise TypeError("File must be opened in binary mode")
                return {"key": "value"}
            with pytest.raises(TypeError, match="binary mode"):
                app.config.from_file(tmp_path, binary_loader)
        finally:
            os.unlink(tmp_path)

    def test_binary_loader_with_binary_mode_succeeds(self):
        """Scenario 2: Binary-mode loader with mode='b' should succeed."""
        app = Flask(__name__)
        tmp_path = _create_temp_config('key="value"', suffix=".toml")
        try:
            def binary_loader(f):
                # Should be opened in binary mode
                if hasattr(f, 'mode') and 'b' not in f.mode:
                    raise TypeError("File must be opened in binary mode")
                return {"TEST_KEY": "foo", "SECRET_KEY": "config"}
            result = app.config.from_file(tmp_path, binary_loader, mode="b")
            assert result is True
            assert app.config["TEST_KEY"] == "foo"
            assert app.config["SECRET_KEY"] == "config"
        finally:
            os.unlink(tmp_path)

    def test_text_loader_with_text_mode_succeeds(self):
        """Scenario 3: Text-mode loader (e.g., json.load) with default mode should succeed."""
        app = Flask(__name__)
        tmp_path = _create_temp_config('{"TEST_KEY": "foo", "SECRET_KEY": "config"}')
        try:
            result = app.config.from_file(tmp_path, json.load)
            assert result is True
            assert app.config["TEST_KEY"] == "foo"
            assert app.config["SECRET_KEY"] == "config"
        finally:
            os.unlink(tmp_path)

    def test_text_loader_with_binary_mode_raises_typeerror(self):
        """Scenario 4: Text-mode loader with mode='b' should fail."""
        app = Flask(__name__)
        tmp_path = _create_temp_config('{"key": "value"}')
        try:
            with pytest.raises(TypeError):
                app.config.from_file(tmp_path, json.load, mode="b")
        finally:
            os.unlink(tmp_path)

    def test_silent_missing_file_binary_mode(self):
        """Scenario 5: Non-existent file with silent=True and binary mode should return False."""
        app = Flask(__name__)
        def binary_loader(f):
            return {"key": "value"}
        result = app.config.from_file("nonexistent.toml", binary_loader, silent=True, mode="b")
        assert result is False

    def test_nonsilent_missing_file_binary_mode(self):
        """Scenario 6: Non-existent file with silent=False and binary mode should raise OSError."""
        app = Flask(__name__)
        def binary_loader(f):
            return {"key": "value"}
        with pytest.raises(OSError):
            app.config.from_file("nonexistent.toml", binary_loader, silent=False, mode="b")

    def test_silent_directory_as_file_binary_mode(self):
        """Scenario 7: Directory path with silent=True and binary mode should return False."""
        app = Flask(__name__)
        # Use a directory that exists (e.g., temp directory)
        tmpdir = tempfile.mkdtemp()
        try:
            def binary_loader(f):
                return {"key": "value"}
            result = app.config.from_file(tmpdir, binary_loader, silent=True, mode="b")
            assert result is False
        finally:
            os.rmdir(tmpdir)

    def test_binary_loader_updates_config(self):
        """Scenario 8: Binary-mode loader with mode='b' should update config with loaded data."""
        app = Flask(__name__)
        tmp_path = _create_temp_config('{"TEST_KEY": "foo", "SECRET_KEY": "config"}', suffix=".json")
        try:
            def binary_loader(f):
                # Simulate a binary-mode loader that returns a mapping
                return {"TEST_KEY": "foo", "SECRET_KEY": "config"}
            result = app.config.from_file(tmp_path, binary_loader, mode="b")
            assert result is True
            assert app.config["TEST_KEY"] == "foo"
            assert app.config["SECRET_KEY"] == "config"
        finally:
            os.unlink(tmp_path)