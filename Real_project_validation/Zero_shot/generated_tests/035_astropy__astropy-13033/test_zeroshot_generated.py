import pytest
import numpy as np
from astropy.time import Time
from astropy.timeseries import TimeSeries

def test_remove_required_column_raises_clear_error():
    """
    Test that removing a required column from a TimeSeries raises a clear
    ValueError mentioning the required columns, not a misleading message.
    """
    time = Time(np.arange(100000, 100003), format='jd')
    ts = TimeSeries(time=time, data={"flux": [99.9, 99.8, 99.7]})
    ts._required_columns = ["time", "flux"]
    
    with pytest.raises(ValueError) as exc_info:
        ts.remove_column("flux")
    
    error_message = str(exc_info.value)
    # The error should mention both required columns, not just 'time'
    assert "time" in error_message
    assert "flux" in error_message
    # The error should not be the misleading one
    assert "expected 'time' as the first columns but found 'time'" not in error_message

def test_remove_required_column_single_required():
    """
    Test that removing a single required column (time) still gives a clear error.
    """
    time = Time(np.arange(100000, 100003), format='jd')
    ts = TimeSeries(time=time, data={"flux": [99.9, 99.8, 99.7]})
    
    with pytest.raises(ValueError) as exc_info:
        ts.remove_column("time")
    
    error_message = str(exc_info.value)
    assert "time" in error_message
    assert "expected" in error_message

def test_remove_required_column_multiple_required():
    """
    Test that removing one of multiple required columns gives a clear error
    mentioning all required columns.
    """
    time = Time(np.arange(100000, 100003), format='jd')
    ts = TimeSeries(time=time, data={"a": [1, 2, 3], "b": [4, 5, 6]})
    ts._required_columns = ["time", "a", "b"]
    
    with pytest.raises(ValueError) as exc_info:
        ts.remove_column("b")
    
    error_message = str(exc_info.value)
    assert "time" in error_message
    assert "a" in error_message
    assert "b" in error_message
    # Should not be the misleading message
    assert "expected 'time' as the first columns but found 'time'" not in error_message

def test_remove_required_column_keeps_other_columns():
    """
    Test that after removing a non-required column, the required columns check
    still works correctly.
    """
    time = Time(np.arange(100000, 100003), format='jd')
    ts = TimeSeries(time=time, data={"flux": [99.9, 99.8, 99.7], "extra": [1, 2, 3]})
    ts._required_columns = ["time", "flux"]
    
    # Removing a non-required column should work fine
    ts.remove_column("extra")
    assert "extra" not in ts.colnames
    assert "time" in ts.colnames
    assert "flux" in ts.colnames
    
    # Now removing a required column should raise an error
    with pytest.raises(ValueError) as exc_info:
        ts.remove_column("flux")
    
    error_message = str(exc_info.value)
    assert "time" in error_message
    assert "flux" in error_message