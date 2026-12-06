import os
import json
import tempfile
import shutil
import pytest

import flask


class TestConfigFromFileMode:
    @pytest.fixture(autouse=True)
    def setup_method(self, tmp_path):
        self.app = flask.Flask(__name__)
        self.app.config["TEST_KEY"] = "original"
        self.temp_dir = tmp_path

    def _create_toml_file(self, filename="config.toml"):
        path = os.path.join(self.temp_dir, filename)
        with open(path, "wb") as f:
            f.write(b'TEST_KEY="foo"\nSECRET_KEY="config"\n')
        return path

    def _create_json_file(self, filename="config.json"):
        path = os.path.join(self.temp_dir, filename)
        with open(path, "w") as f:
            json.dump({"TEST_KEY": "foo", "SECRET_KEY": "config"}, f)
        return path

    def test_toml_loading_with_binary_mode(self):
        """Scenario 1: Loading a TOML config file with binary mode using tomllib.load"""
        tomllib = pytest.importorskip("tomllib", reason="tomllib added in 3.11")
        path = self._create_toml_file()
        self.app.config.root_path = str(self.temp_dir)
        result = self.app.config.from_file("config.toml", tomllib.load, text=False)
        assert result
        assert self.app.config["TEST_KEY"] == "foo"
        assert self.app.config["SECRET_KEY"] == "config"

    def test_json_loading_with_default_text_mode(self):
        """Scenario 2: Loading a JSON config file with default text mode using json.load"""
        path = self._create_json_file()
        self.app.config.root_path = str(self.temp_dir)
        result = self.app.config.from_file("config.json", json.load)
        assert result
        assert self.app.config["TEST_KEY"] == "foo"
        assert self.app.config["SECRET_KEY"] == "config"

    def test_toml_loading_with_text_mode_raises_typeerror(self):
        """Scenario 3: Loading a TOML config file with text mode (incorrect usage)"""
        tomllib = pytest.importorskip("tomllib", reason="tomllib added in 3.11")
        path = self._create_toml_file()
        self.app.config.root_path = str(self.temp_dir)
        with pytest.raises(TypeError) as excinfo:
            self.app.config.from_file("config.toml", tomllib.load)
        assert "binary mode" in str(excinfo.value)

    def test_custom_binary_loader(self):
        """Scenario 4: Loading a config file with a custom loader that expects binary mode"""
        def custom_binary_loader(file_obj):
            content = file_obj.read()
            if isinstance(content, bytes):
                return {"loaded": "binary"}
            raise TypeError("Expected binary mode")

        path = os.path.join(self.temp_dir, "test.bin")
        with open(path, "wb") as f:
            f.write(b"some binary data")
        self.app.config.root_path = str(self.temp_dir)
        result = self.app.config.from_file("test.bin", custom_binary_loader, text=False)
        assert result
        assert self.app.config["loaded"] == "binary"

    def test_custom_text_loader(self):
        """Scenario 5: Loading a config file with a custom loader that expects text mode"""
        def custom_text_loader(file_obj):
            content = file_obj.read()
            if isinstance(content, str):
                return {"loaded": "text"}
            raise TypeError("Expected text mode")

        path = os.path.join(self.temp_dir, "test.txt")
        with open(path, "w") as f:
            f.write("some text data")
        self.app.config.root_path = str(self.temp_dir)
        result = self.app.config.from_file("test.txt", custom_text_loader, text=True)
        assert result
        assert self.app.config["loaded"] == "text"

    def test_silent_binary_mode_nonexistent_file(self):
        """Scenario 6: Loading a non-existent file with silent=True and binary mode"""
        tomllib = pytest.importorskip("tomllib", reason="tomllib added in 3.11")
        self.app.config.root_path = str(self.temp_dir)
        result = self.app.config.from_file("nonexistent.toml", tomllib.load, silent=True, text=False)
        assert not result
        assert self.app.config["TEST_KEY"] == "original"

    def test_nonsilent_binary_mode_nonexistent_file(self):
        """Scenario 7: Loading a non-existent file with silent=False and binary mode"""
        tomllib = pytest.importorskip("tomllib", reason="tomllib added in 3.11")
        self.app.config.root_path = str(self.temp_dir)
        with pytest.raises(FileNotFoundError):
            self.app.config.from_file("nonexistent.toml", tomllib.load, silent=False, text=False)