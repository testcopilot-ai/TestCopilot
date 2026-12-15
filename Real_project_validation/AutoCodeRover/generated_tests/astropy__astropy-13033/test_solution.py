import pytest
import numpy as np
from astropy.time import Time
from astropy.timeseries import TimeSeries

def test_remove_required_column_raises_value_error():
    """Test that removing a required column raises ValueError with clear message."""
    time = Time(np.arange(100000, 100003), format='jd')
    ts = TimeSeries(time=time, data={"flux": [99.9, 99.8, 99.7]})
    ts._required_columns = ["time", "flux"]
    with pytest.raises(ValueError, match="required columns are missing"):
        ts.remove_column("flux")

def test_remove_required_column_time_raises_value_error():
    """Test that removing the time column (required by default) raises ValueError."""
    time = Time(np.arange(100000, 100003), format='jd')
    ts = TimeSeries(time=time, data={"flux": [99.9, 99.8, 99.7]})
    with pytest.raises(ValueError, match="required columns are missing"):
        ts.remove_column("time")

def test_remove_required_column_does_not_affect_other_columns():
    """Test that removing a non-required column works fine."""
    time = Time(np.arange(100000, 100003), format='jd')
    ts = TimeSeries(time=time, data={"flux": [99.9, 99.8, 99.7], "extra": [1, 2, 3]})
    ts._required_columns = ["time", "flux"]
    ts.remove_column("extra")
    assert "extra" not in ts.colnames
    assert "time" in ts.colnames
    assert "flux" in ts.colnames

def test_remove_required_column_after_adding_required_columns():
    """Test that removing a column that was added to required columns fails."""
    time = Time(np.arange(100000, 100003), format='jd')
    ts = TimeSeries(time=time, data={"flux": [99.9, 99.8, 99.7], "mag": [10.0, 10.1, 10.2]})
    ts._required_columns = ["time", "flux", "mag"]
    with pytest.raises(ValueError, match="required columns are missing"):
        ts.remove_column("mag")

def test_remove_required_column_multiple_required_columns():
    """Test that removing one of multiple required columns raises error."""
    time = Time(np.arange(100000, 100003), format='jd')
    ts = TimeSeries(time=time, data={"flux": [99.9, 99.8, 99.7], "mag": [10.0, 10.1, 10.2], "extra": [1, 2, 3]})
    ts._required_columns = ["time", "flux", "mag"]
    with pytest.raises(ValueError, match="required columns are missing"):
        ts.remove_column("flux")

def test_remove_required_column_does_not_raise_for_non_required():
    """Test that removing a column not in required columns works."""
    time = Time(np.arange(100000, 100003), format='jd')
    ts = TimeSeries(time=time, data={"flux": [99.9, 99.8, 99.7], "mag": [10.0, 10.1, 10.2]})
    ts._required_columns = ["time", "flux"]
    ts.remove_column("mag")
    assert "mag" not in ts.colnames
    assert "time" in ts.colnames
    assert "flux" in ts.colnames

def test_remove_required_column_clear_error_message():
    """Test that the error message clearly indicates required columns are missing."""
    time = Time(np.arange(100000, 100003), format='jd')
    ts = TimeSeries(time=time, data={"flux": [99.9, 99.8, 99.7]})
    ts._required_columns = ["time", "flux"]
    try:
        ts.remove_column("flux")
    except ValueError as e:
        error_message = str(e)
        assert "required columns are missing" in error_message
        assert "expected 'time' as the first columns but found 'time'" not in error_message
