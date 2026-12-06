import os
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch, MagicMock
import urllib.request

# Import the module under test
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
from cache_zenodo_svg import download_or_cache, _get_xdg_cache_dir


class TestDownloadOrCache(unittest.TestCase):
    """Regression tests for download_or_cache function."""

    def setUp(self):
        # Save original environment
        self.original_env = os.environ.copy()
        # Create a temporary directory for cache
        self.temp_dir = tempfile.mkdtemp()
        os.environ['XDG_CACHE_HOME'] = self.temp_dir

    def tearDown(self):
        # Restore environment
        os.environ.clear()
        os.environ.update(self.original_env)
        # Clean up temp directory
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_cache_hit_returns_cached_data(self):
        """Test that cached data is returned when cache file exists."""
        version = "v3.11.0"
        cache_content = b"cached data"
        
        # Create cache directory and file
        cache_dir = Path(self.temp_dir, "matplotlib")
        cache_dir.mkdir(parents=True, exist_ok=True)
        (cache_dir / version).write_bytes(cache_content)
        
        # Call the function
        result = download_or_cache("http://example.com/data", version)
        
        # Verify cached data is returned
        self.assertIsInstance(result, BytesIO)
        self.assertEqual(result.read(), cache_content)

    def test_download_when_cache_missing(self):
        """Test that data is downloaded when cache directory doesn't exist."""
        version = "v3.11.0"
        download_content = b"downloaded data"
        
        # Remove XDG_CACHE_HOME to simulate no cache
        del os.environ['XDG_CACHE_HOME']
        
        # Mock urlopen to return test data
        with patch('urllib.request.urlopen') as mock_urlopen:
            mock_response = MagicMock()
            mock_response.read.return_value = download_content
            mock_urlopen.return_value.__enter__.return_value = mock_response
            
            result = download_or_cache("http://example.com/data", version)
            
            # Verify downloaded data is returned
            self.assertIsInstance(result, BytesIO)
            self.assertEqual(result.read(), download_content)
            mock_urlopen.assert_called_once()

    def test_cache_hit_with_empty_file(self):
        """Test that empty cached file is returned without download."""
        version = "v3.11.0"
        
        # Create cache directory and empty file
        cache_dir = Path(self.temp_dir, "matplotlib")
        cache_dir.mkdir(parents=True, exist_ok=True)
        (cache_dir / version).write_bytes(b"")
        
        # Call the function
        result = download_or_cache("http://example.com/data", version)
        
        # Verify empty BytesIO is returned
        self.assertIsInstance(result, BytesIO)
        self.assertEqual(result.read(), b"")

    def test_network_error_handling(self):
        """Test that network errors are raised when cache is unavailable."""
        version = "v3.11.0"
        
        # Remove XDG_CACHE_HOME to simulate no cache
        del os.environ['XDG_CACHE_HOME']
        
        # Mock urlopen to raise URLError
        with patch('urllib.request.urlopen') as mock_urlopen:
            mock_urlopen.side_effect = urllib.request.URLError("Network error")
            
            with self.assertRaises(urllib.request.URLError):
                download_or_cache("http://invalid.url/data", version)

    def test_cache_not_overwritten_on_second_call(self):
        """Test that existing cache file is not overwritten."""
        version = "v3.11.0"
        original_content = b"original cached data"
        
        # Create cache directory and file
        cache_dir = Path(self.temp_dir, "matplotlib")
        cache_dir.mkdir(parents=True, exist_ok=True)
        (cache_dir / version).write_bytes(original_content)
        
        # Call the function twice
        result1 = download_or_cache("http://example.com/data", version)
        result2 = download_or_cache("http://example.com/data", version)
        
        # Verify both calls return the same cached data
        self.assertEqual(result1.read(), original_content)
        self.assertEqual(result2.read(), original_content)
        
        # Verify cache file still contains original content
        self.assertEqual((cache_dir / version).read_bytes(), original_content)

    def test_cache_filename_uses_version(self):
        """Test that cache file is named after version string."""
        version = "v3.11.0"
        cache_content = b"cached data"
        
        # Create cache directory and file
        cache_dir = Path(self.temp_dir, "matplotlib")
        cache_dir.mkdir(parents=True, exist_ok=True)
        (cache_dir / version).write_bytes(cache_content)
        
        # Call the function
        download_or_cache("http://example.com/data", version)
        
        # Verify cache file exists with version name
        self.assertTrue((cache_dir / version).exists())
        self.assertFalse((cache_dir / "http://example.com/data").exists())

    def test_different_versions_cached_separately(self):
        """Test that different versions are cached separately."""
        version1 = "v3.11.0"
        version2 = "v3.10.0"
        content1 = b"content for v3.11.0"
        content2 = b"content for v3.10.0"
        
        # Create cache directory
        cache_dir = Path(self.temp_dir, "matplotlib")
        cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Cache first version
        (cache_dir / version1).write_bytes(content1)
        
        # Mock urlopen for second version download
        with patch('urllib.request.urlopen') as mock_urlopen:
            mock_response = MagicMock()
            mock_response.read.return_value = content2
            mock_urlopen.return_value.__enter__.return_value = mock_response
            
            # Call function with different version
            result = download_or_cache("http://example.com/data", version2)
            
            # Verify second version was downloaded
            self.assertEqual(result.read(), content2)
            
            # Verify both cache files exist
            self.assertTrue((cache_dir / version1).exists())
            self.assertTrue((cache_dir / version2).exists())
            
            # Verify content is correct for each version
            self.assertEqual((cache_dir / version1).read_bytes(), content1)
            self.assertEqual((cache_dir / version2).read_bytes(), content2)

    def test_cache_dir_is_file_handling(self):
        """Test graceful handling when cache path is a file."""
        version = "v3.11.0"
        
        # Create a file at the cache directory path
        cache_path = Path(self.temp_dir, "matplotlib")
        cache_path.write_text("This is a file, not a directory")
        
        # Mock urlopen to return test data
        download_content = b"downloaded data"
        with patch('urllib.request.urlopen') as mock_urlopen:
            mock_response = MagicMock()
            mock_response.read.return_value = download_content
            mock_urlopen.return_value.__enter__.return_value = mock_response
            
            # Call the function - should handle gracefully
            result = download_or_cache("http://example.com/data", version)
            
            # Verify downloaded data is returned
            self.assertIsInstance(result, BytesIO)
            self.assertEqual(result.read(), download_content)
            mock_urlopen.assert_called_once()


if __name__ == '__main__':
    unittest.main()