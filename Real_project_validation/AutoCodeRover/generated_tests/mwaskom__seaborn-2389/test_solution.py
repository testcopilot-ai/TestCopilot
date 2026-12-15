import pytest
import pandas as pd
import numpy as np
from pandas.testing import assert_series_equal

# Import the actual function from the repository
from pandas.core.dtypes.cast import _preprocess_colors

def test_fillna_with_missing_category_raises_valueerror():
    """Test that fillna with 'white' raises ValueError when 'white' is not in categories."""
    colors = pd.Categorical(['red', 'blue', 'green'], categories=['red', 'blue', 'green'])
    with pytest.raises(ValueError, match="fill value must be in categories"):
        _preprocess_colors(colors)

def test_fillna_with_existing_category_succeeds():
    """Test that fillna with 'white' works when 'white' is in categories."""
    colors = pd.Categorical(['red', 'blue', 'green', None], categories=['red', 'blue', 'green', 'white'])
    result = _preprocess_colors(colors)
    expected = pd.Categorical(['red', 'blue', 'green', 'white'], categories=['red', 'blue', 'green', 'white'])
    assert_series_equal(pd.Series(result), pd.Series(expected))

def test_fillna_with_no_nas_does_not_change():
    """Test that fillna does not change values when there are no NAs."""
    colors = pd.Categorical(['red', 'blue', 'green'], categories=['red', 'blue', 'green', 'white'])
    result = _preprocess_colors(colors)
    expected = pd.Categorical(['red', 'blue', 'green'], categories=['red', 'blue', 'green', 'white'])
    assert_series_equal(pd.Series(result), pd.Series(expected))

def test_fillna_with_multiple_nas():
    """Test that fillna replaces multiple NAs correctly."""
    colors = pd.Categorical(['red', None, 'blue', None, 'green'], categories=['red', 'blue', 'green', 'white'])
    result = _preprocess_colors(colors)
    expected = pd.Categorical(['red', 'white', 'blue', 'white', 'green'], categories=['red', 'blue', 'green', 'white'])
    assert_series_equal(pd.Series(result), pd.Series(expected))

def test_fillna_with_all_nas():
    """Test that fillna works when all values are NA."""
    colors = pd.Categorical([None, None, None], categories=['red', 'blue', 'green', 'white'])
    result = _preprocess_colors(colors)
    expected = pd.Categorical(['white', 'white', 'white'], categories=['red', 'blue', 'green', 'white'])
    assert_series_equal(pd.Series(result), pd.Series(expected))

def test_fillna_with_empty_categorical():
    """Test that fillna works with an empty categorical."""
    colors = pd.Categorical([], categories=['red', 'blue', 'green', 'white'])
    result = _preprocess_colors(colors)
    expected = pd.Categorical([], categories=['red', 'blue', 'green', 'white'])
    assert_series_equal(pd.Series(result), pd.Series(expected))

def test_fillna_with_white_not_in_categories_but_no_nas():
    """Test that no error occurs when 'white' is not in categories but there are no NAs."""
    colors = pd.Categorical(['red', 'blue', 'green'], categories=['red', 'blue', 'green'])
    result = _preprocess_colors(colors)
    expected = pd.Categorical(['red', 'blue', 'green'], categories=['red', 'blue', 'green'])
    assert_series_equal(pd.Series(result), pd.Series(expected))
