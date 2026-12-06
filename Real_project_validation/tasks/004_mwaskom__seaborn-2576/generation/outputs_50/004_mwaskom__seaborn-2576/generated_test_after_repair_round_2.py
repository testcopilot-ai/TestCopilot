import unittest
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock
import seaborn as sns
from seaborn.utils import load_dataset, get_dataset_names, get_data_home
import os
import tempfile
import shutil

class TestLoadDatasetRegression(unittest.TestCase):
    """Regression tests for sns.load_dataset() functionality."""

    def setUp(self):
        # Create a temporary directory for caching
        self.test_cache_dir = tempfile.mkdtemp()
        self.original_cache = os.environ.get('SEABORN_DATA_DIR')
        os.environ['SEABORN_DATA_DIR'] = self.test_cache_dir
        
        # Sample CSV data for mocking
        self.sample_data = "col1,col2\n1,2\n3,4\n5,6"
        
    def tearDown(self):
        # Clean up temporary directory
        if self.original_cache:
            os.environ['SEABORN_DATA_DIR'] = self.original_cache
        else:
            del os.environ['SEABORN_DATA_DIR']
        shutil.rmtree(self.test_cache_dir, ignore_errors=True)

    @patch('seaborn.utils.urlretrieve')
    @patch('seaborn.utils.urlopen')
    def test_dataset_with_special_characters(self, mock_urlopen, mock_urlretrieve):
        """Test loading dataset with special characters in name."""
        # Mock the dataset names URL to include our test dataset
        mock_response = MagicMock()
        mock_response.read.return_value = b"test_dataset\n"
        mock_urlopen.return_value = mock_response
        
        # Mock the CSV download
        mock_urlretrieve.side_effect = lambda url, path: open(path, 'w').write(self.sample_data)
        
        # This should not raise an error
        try:
            df = load_dataset("test_dataset")
            self.assertIsInstance(df, pd.DataFrame)
            self.assertEqual(df.shape, (3, 2))
        except Exception as e:
            self.fail(f"load_dataset raised an unexpected exception: {e}")

    @patch('seaborn.utils.urlretrieve')
    @patch('seaborn.utils.urlopen')
    def test_nonexistent_dataset_raises_error(self, mock_urlopen, mock_urlretrieve):
        """Test that nonexistent dataset raises informative error."""
        # Mock dataset names to not include our dataset
        mock_response = MagicMock()
        mock_response.read.return_value = b"existing_dataset\n"
        mock_urlopen.return_value = mock_response
        
        with self.assertRaises((ValueError, FileNotFoundError, Exception)) as context:
            load_dataset("nonexistent_dataset")
        
        # Error message should be informative
        error_msg = str(context.exception)
        self.assertIn("nonexistent_dataset", error_msg)

    @patch('seaborn.utils.urlretrieve')
    @patch('seaborn.utils.urlopen')
    def test_dataset_caching(self, mock_urlopen, mock_urlretrieve):
        """Test that datasets are cached after first load."""
        # Mock dataset names
        mock_response = MagicMock()
        mock_response.read.return_value = b"cached_test\n"
        mock_urlopen.return_value = mock_response
        
        # Mock CSV download
        mock_urlretrieve.side_effect = lambda url, path: open(path, 'w').write(self.sample_data)
        
        # First call should download
        df1 = load_dataset("cached_test")
        self.assertIsInstance(df1, pd.DataFrame)
        
        # Reset mock to verify second call doesn't download
        mock_urlretrieve.reset_mock()
        
        # Second call should use cache
        df2 = load_dataset("cached_test")
        self.assertIsInstance(df2, pd.DataFrame)
        pd.testing.assert_frame_equal(df1, df2)
        
        # Verify no additional download was made
        mock_urlretrieve.assert_not_called()

    @patch('seaborn.utils.urlretrieve')
    @patch('seaborn.utils.urlopen')
    def test_dataset_name_is_python_keyword(self, mock_urlopen, mock_urlretrieve):
        """Test loading dataset with Python keyword name."""
        # Mock dataset names
        mock_response = MagicMock()
        mock_response.read.return_value = b"list\n"
        mock_urlopen.return_value = mock_response
        
        # Mock CSV download
        mock_urlretrieve.side_effect = lambda url, path: open(path, 'w').write(self.sample_data)
        
        try:
            df = load_dataset("list")
            self.assertIsInstance(df, pd.DataFrame)
        except Exception as e:
            self.fail(f"load_dataset raised an unexpected exception for keyword name: {e}")

    @patch('seaborn.utils.urlretrieve')
    @patch('seaborn.utils.urlopen')
    def test_case_insensitive_dataset_name(self, mock_urlopen, mock_urlretrieve):
        """Test case-insensitive dataset name matching."""
        # Mock dataset names with lowercase
        mock_response = MagicMock()
        mock_response.read.return_value = b"testdata\n"
        mock_urlopen.return_value = mock_response
        
        # Mock CSV download
        mock_urlretrieve.side_effect = lambda url, path: open(path, 'w').write(self.sample_data)
        
        try:
            df = load_dataset("TestData")
            self.assertIsInstance(df, pd.DataFrame)
        except Exception as e:
            self.fail(f"load_dataset raised an unexpected exception for case-insensitive name: {e}")

    @patch('seaborn.utils.urlretrieve')
    @patch('seaborn.utils.urlopen')
    def test_empty_dataset_name_raises_error(self, mock_urlopen, mock_urlretrieve):
        """Test that empty dataset name raises error."""
        with self.assertRaises((ValueError, TypeError, Exception)):
            load_dataset("")
        
        with self.assertRaises((ValueError, TypeError, Exception)):
            load_dataset("   ")

    @patch('seaborn.utils.urlretrieve')
    @patch('seaborn.utils.urlopen')
    def test_long_dataset_name(self, mock_urlopen, mock_urlretrieve):
        """Test loading dataset with very long name."""
        long_name = "a" * 150  # 150 character name
        
        # Mock dataset names to include long name
        mock_response = MagicMock()
        mock_response.read.return_value = f"{long_name}\n".encode()
        mock_urlopen.return_value = mock_response
        
        # Mock CSV download
        mock_urlretrieve.side_effect = lambda url, path: open(path, 'w').write(self.sample_data)
        
        try:
            df = load_dataset(long_name)
            self.assertIsInstance(df, pd.DataFrame)
        except Exception as e:
            self.fail(f"load_dataset raised an unexpected exception for long name: {e}")

    @patch('seaborn.utils.urlretrieve')
    @patch('seaborn.utils.urlopen')
    def test_dataset_name_with_url_unsafe_characters(self, mock_urlopen, mock_urlretrieve):
        """Test dataset name with URL-unsafe characters."""
        # Mock dataset names
        mock_response = MagicMock()
        mock_response.read.return_value = b"test data\n"
        mock_urlopen.return_value = mock_response
        
        # Mock CSV download
        mock_urlretrieve.side_effect = lambda url, path: open(path, 'w').write(self.sample_data)
        
        try:
            df = load_dataset("test data")
            self.assertIsInstance(df, pd.DataFrame)
        except Exception as e:
            self.fail(f"load_dataset raised an unexpected exception for name with spaces: {e}")

if __name__ == '__main__':
    unittest.main()